"""Evaluate the trained models on the held-out test split and compare them with TF-IDF baselines.

Usage (after scripts/train.py):
    python scripts/evaluate.py

Writes artifacts/metrics.json, artifacts/test_predictions.csv and the charts in docs/figures/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from salesbot import __version__, configure_logging  # noqa: E402
from salesbot.charts import agreement_k_chart, hit_rate_chart, token_f1_chart  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.evaluation import (  # noqa: E402
    agreement_sweep,
    combined_metrics,
    ranking_metrics,
    rate,
    rate_by_group,
    semantic_question_rankings,
    served_picks,
    tfidf_question_rankings,
    tfidf_response_rankings,
)
from salesbot.models import ModelManager, ResponsePredictor  # noqa: E402
from salesbot.preprocessing import TextPreprocessor  # noqa: E402

SWEEP = range(1, 11)  # the predictor ranks 10 replies per method so the rule can be replayed for every k

logger = logging.getLogger("evaluate")


def _positive_int(value: str) -> int:
    """argparse type for options that must be at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--figures-dir", default=str(ROOT / "docs" / "figures"))
    parser.add_argument("--top-k", type=_positive_int, default=5)
    return parser.parse_args(argv)


def _ids(ranked: list[tuple[int, float]]) -> list[int]:
    """Reply IDs of a ranked (ID, score) list."""
    return [idx for idx, _ in ranked]


def evaluate(predictor: ResponsePredictor, train_df: pd.DataFrame, test_df: pd.DataFrame, k: int):
    """Score every method on the test messages. Returns (metrics, per-message rows)."""
    manager = predictor.model_manager
    manager.load()
    responses = manager.responses
    mapping = manager.label_mapping
    gold = [mapping[a] for a in test_df["answer"]]
    questions = list(test_df["question"])
    train_questions = list(train_df["question"])
    train_ids = [mapping[a] for a in train_df["answer"]]

    predictions = [predictor.predict(q) for q in questions]
    classifier_rankings = [_ids(p.classifier_top) for p in predictions]
    semantic_rankings = [_ids(p.semantic_top) for p in predictions]
    tfidf_response = tfidf_response_rankings(questions, responses, k)
    tfidf_question = tfidf_question_rankings(train_questions, train_ids, questions, k)

    def encode(texts):
        texts = [TextPreprocessor.strip_speaker(t) for t in texts]
        return manager.semantic_model.encode(texts, normalize_embeddings=True)

    semantic_question = semantic_question_rankings(encode, train_questions, train_ids, questions, k)

    seen = set(train_df["answer"])
    seen_groups = ["seen" if a in seen else "unseen" for a in test_df["answer"]]
    picks = served_picks(predictions, k)
    served_hits = [chosen == true_id for (chosen, _), true_id in zip(picks, gold)]
    n = len(gold)
    metrics = {
        "version": __version__,
        "top_k": k,
        "test_messages": n,
        "responses_in_bank": len(responses),
        "test_replies_seen_in_training": rate(sum(1 for a in test_df["answer"] if a in seen), n),
        "classifier": ranking_metrics(classifier_rankings, gold, responses, k),
        "semantic": ranking_metrics(semantic_rankings, gold, responses, k),
        **combined_metrics(predictions, gold, responses, k),
        "baselines": {
            "tfidf_response": ranking_metrics(tfidf_response, gold, responses, k),
            "tfidf_question": ranking_metrics(tfidf_question, gold, responses, k),
        },
        "experiments": {
            "semantic_question": ranking_metrics(semantic_question, gold, responses, k),
            "combined_by_reply_seen": rate_by_group(served_hits, seen_groups),
            "agreement_k": agreement_sweep(predictions, gold, list(SWEEP)),
        },
    }

    # Similarity of the returned reply; it is always among the semantic matches the predictor ranked
    similarities = []
    for prediction, (chosen, _) in zip(predictions, picks):
        similarities.append(round(dict(prediction.semantic_top)[chosen], 4))

    rows = pd.DataFrame(
        {
            "question": questions,
            "true_reply": [responses[g] for g in gold],
            "returned_reply": [responses[chosen] for chosen, _ in picks],
            "method": [method for _, method in picks],
            "similarity": similarities,
            "classifier_reply": [responses[r[0]] for r in classifier_rankings],
            "classifier_confidence": [round(p.classifier_confidence, 4) for p in predictions],
            "semantic_reply": [responses[r[0]] for r in semantic_rankings],
            "nearest_question_reply": [responses[r[0]] for r in semantic_question],
            "true_reply_in_training": [g == "seen" for g in seen_groups],
            "exact_match": served_hits,
        }
    )
    return metrics, rows


def write_charts(figures: Path, metrics: dict) -> None:
    """Save the three SVG charts shown on the Performance page and in docs/figures."""
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "hit_rate.svg").write_text(hit_rate_chart(metrics), encoding="utf-8")
    (figures / "token_f1.svg").write_text(token_f1_chart(metrics), encoding="utf-8")
    (figures / "agreement_k.svg").write_text(agreement_k_chart(metrics), encoding="utf-8")


def log_summary(metrics: dict, k: int) -> None:
    """One line per method, then the agreement rule split by seen/unseen reply and its best k."""
    logger.info("Test messages: %d", metrics["test_messages"])
    ranked_methods = [
        ("classifier", metrics["classifier"]),
        ("semantic", metrics["semantic"]),
        ("tfidf reply match", metrics["baselines"]["tfidf_response"]),
        ("tfidf nearest question", metrics["baselines"]["tfidf_question"]),
        ("semantic nearest question", metrics["experiments"]["semantic_question"]),
    ]
    for name, block in ranked_methods:
        logger.info(
            "%-22s top-1 %.3f  top-%d %.3f  token F1 %.3f",
            name,
            block["top1"]["rate"],
            k,
            block[f"top{k}"]["rate"],
            block["token_f1"],
        )
    logger.info(
        "%-22s top-1 %.3f  token F1 %.3f",
        "agreement rule",
        metrics["combined"]["top1"]["rate"],
        metrics["combined"]["token_f1"],
    )
    by_seen = metrics["experiments"]["combined_by_reply_seen"]
    by_seen_text = ", ".join(f"{group} {r['rate']:.3f} (n={r['n']})" for group, r in by_seen.items())
    logger.info("Agreement rule by reply: %s", by_seen_text)
    best_k, best = max(metrics["experiments"]["agreement_k"].items(), key=lambda item: item[1]["rate"])
    logger.info("Best k for the agreement rule: %s (top-1 %.3f); the app uses %d", best_k, best["rate"], k)


def main(argv=None) -> None:
    args = parse_args(argv)
    configure_logging()
    config = ModelConfig(artifacts_dir=args.artifacts_dir, top_k=max(args.top_k, max(SWEEP)))
    root = Path(args.artifacts_dir)
    train_df = pd.read_csv(root / "splits" / "train.csv", keep_default_na=False)
    test_df = pd.read_csv(root / "splits" / "test.csv", keep_default_na=False)

    predictor = ResponsePredictor(ModelManager(config))
    metrics, rows = evaluate(predictor, train_df, test_df, args.top_k)

    training_config = Path(config.model_path) / "training_config.json"
    if training_config.exists():
        metrics["training"] = json.loads(training_config.read_text(encoding="utf-8"))
        if metrics["training"].get("stopped_by_time_limit"):
            logger.warning("The classifier was trained with a cut-short schedule (--max-minutes); see metrics.json")

    (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows.to_csv(root / "test_predictions.csv", index=False)
    figures = Path(args.figures_dir)
    write_charts(figures, metrics)

    log_summary(metrics, args.top_k)
    logger.info("Wrote %s and charts in %s", root / "metrics.json", figures)


if __name__ == "__main__":
    main()
