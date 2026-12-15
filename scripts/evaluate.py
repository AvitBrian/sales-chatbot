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
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from salesbot import __version__, configure_logging  # noqa: E402
from salesbot.charts import hit_rate_chart, rule_chart, token_f1_chart  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.evaluation import (  # noqa: E402
    compare_rules,
    ranking_metrics,
    rate,
    rule_label,
    rule_rankings,
    tfidf_question_rankings,
    tfidf_response_rankings,
)
from salesbot.models import RULE_MATCHER, ModelManager, ResponsePredictor  # noqa: E402

logger = logging.getLogger("evaluate")


def _positive_int(value: str) -> int:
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


def _rule_table(test_results: list[dict], validation: list[dict], in_use: dict, n: int) -> dict:
    val_top1 = {r["label"]: r["top1"] for r in validation}
    return {
        "in_use": rule_label(in_use),
        "options": {
            r["label"]: {"val_top1": val_top1.get(r["label"]), "test_top1": rate(round(r["top1"] * n), n)}
            for r in test_results
        },
    }


def evaluate(predictor: ResponsePredictor, train_df: pd.DataFrame, test_df: pd.DataFrame, k: int, validation=()):
    """Score the app, the matcher alone and the baselines on the test messages. Returns (metrics, rows)."""
    manager = predictor.model_manager
    manager.load()
    responses = manager.responses
    mapping = manager.label_mapping
    gold = [mapping[a] for a in test_df["answer"]]
    questions = list(test_df["question"])
    train_ids = [mapping[a] for a in train_df["answer"]]
    train_questions = list(train_df["question"])

    scored = [predictor.score(q) for q in questions]
    app_rankings = rule_rankings(scored, manager.rule, k)
    matcher_rankings = rule_rankings(scored, {"name": RULE_MATCHER}, k)
    predictions = [predictor.predict(q) for q in questions]
    in_shortlist = [g in set(map(int, shortlist)) for g, (_, shortlist, _) in zip(gold, scored)]

    n = len(gold)
    methods = Counter(p.method for p in predictions)
    metrics = {
        "version": __version__,
        "top_k": k,
        "test_messages": n,
        "responses_in_bank": len(responses),
        "depth": manager.depth,
        "app": {
            **ranking_metrics(app_rankings, gold, responses, k),
            "answered_by": {m: rate(c, n) for m, c in sorted(methods.items())},
        },
        "matcher": ranking_metrics(matcher_rankings, gold, responses, k),
        "shortlist_recall": rate(sum(in_shortlist), n),
        "rules": _rule_table(compare_rules(scored, gold), list(validation), manager.rule, n),
        "baselines": {
            "tfidf_response": ranking_metrics(tfidf_response_rankings(questions, responses, k), gold, responses, k),
            "tfidf_question": ranking_metrics(
                tfidf_question_rankings(train_questions, train_ids, questions, k), gold, responses, k
            ),
        },
    }

    rows = pd.DataFrame(
        {
            "question": questions,
            "true_reply": [responses[g] for g in gold],
            "returned_reply": [p.response for p in predictions],
            "method": [p.method for p in predictions],
            "similarity": [round(p.similarity, 4) for p in predictions],
            "rerank_score": [round(p.rerank_score, 4) for p in predictions],
            "matcher_reply": [responses[r[0]] for r in matcher_rankings],
            "true_reply_in_shortlist": in_shortlist,
            "exact_match": [p.response_id == g for p, g in zip(predictions, gold)],
        }
    )
    return metrics, rows


def write_charts(figures: Path, metrics: dict) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "hit_rate.svg").write_text(hit_rate_chart(metrics), encoding="utf-8")
    (figures / "token_f1.svg").write_text(token_f1_chart(metrics), encoding="utf-8")
    (figures / "rules.svg").write_text(rule_chart(metrics), encoding="utf-8")


def log_summary(metrics: dict, k: int) -> None:
    logger.info("Test messages: %d", metrics["test_messages"])
    for name, block in [
        ("app", metrics["app"]),
        ("matcher alone", metrics["matcher"]),
        ("tfidf reply match", metrics["baselines"]["tfidf_response"]),
        ("tfidf nearest question", metrics["baselines"]["tfidf_question"]),
    ]:
        logger.info(
            "%-22s top-1 %.3f  top-%d %.3f  token F1 %.3f",
            name,
            block["top1"]["rate"],
            k,
            block[f"top{k}"]["rate"],
            block["token_f1"],
        )
    logger.info("Right reply in the shortlist of %d: %.3f", metrics["depth"], metrics["shortlist_recall"]["rate"])
    logger.info("Rule in use: %s", metrics["rules"]["in_use"])


def main(argv=None) -> None:
    args = parse_args(argv)
    configure_logging()
    config = ModelConfig(artifacts_dir=args.artifacts_dir, top_k=args.top_k)
    root = Path(args.artifacts_dir)
    train_df = pd.read_csv(root / "splits" / "train.csv", keep_default_na=False)
    test_df = pd.read_csv(root / "splits" / "test.csv", keep_default_na=False)
    validation = json.loads(Path(config.settings_path).read_text(encoding="utf-8")).get("validation", [])

    predictor = ResponsePredictor(ModelManager(config))
    metrics, rows = evaluate(predictor, train_df, test_df, args.top_k, validation)

    training_config = root / "training_config.json"
    if training_config.exists():
        metrics["training"] = json.loads(training_config.read_text(encoding="utf-8"))

    (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows.to_csv(root / "test_predictions.csv", index=False)
    figures = Path(args.figures_dir)
    write_charts(figures, metrics)

    log_summary(metrics, args.top_k)
    logger.info("Wrote %s and charts in %s", root / "metrics.json", figures)


if __name__ == "__main__":
    main()
