"""Prepare the data, fine-tune the matcher, then fine-tune BERT to re-rank the matcher's shortlist.

Usage (from the repository root):
    python scripts/train.py                                # about 75 minutes on a laptop CPU
    python scripts/train.py --extra-pairs 0 --hard-negatives 1  # a quick run on the 500-pair sample alone

Writes to artifacts/:
    splits/{train,val,test}.csv     the pairs in each split (split by conversation)
    replies.json                    every distinct reply in all splits; its index is the reply ID
    response_embeddings.npy         matcher embedding of every reply, row i = reply ID i
    sentence_model/                 the fine-tuned matcher
    reranker/                       BERT fine-tuned to score how well a reply answers a message
    reranker.json                   the shortlist size and the rule, chosen on validation, for combining the two
    training_config.json            the settings and history of this run
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from salesbot import __version__, configure_logging
from salesbot.config import ModelConfig
from salesbot.data import DATASET_NAME, extra_training_pairs, load_all_pairs, split_by_conversation
from salesbot.evaluation import choose_rule, compare_rules, rule_label
from salesbot.models import score_message

logger = logging.getLogger("train")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="bert-base-uncased", help="Hugging Face model or local folder")
    parser.add_argument("--semantic-model", default="sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
    parser.add_argument("--data-file", help="local CSV/JSON Lines copy of the dataset (columns '0'..'19')")
    parser.add_argument("--n-pairs", type=int, default=500, help="pairs to split; 0 = all")
    parser.add_argument(
        "--extra-pairs", type=int, default=5000, help="more training pairs from conversations outside those splits"
    )
    parser.add_argument("--depth", type=int, default=10, help="how many replies the matcher shortlists")
    parser.add_argument(
        "--hard-negatives", type=int, default=2, help="wrong replies close in meaning, per training message"
    )
    parser.add_argument(
        "--random-negatives", type=int, default=1, help="wrong replies picked at random, per training message"
    )
    parser.add_argument(
        "--near-copy",
        type=float,
        default=0.9,
        help="a wrong reply this similar to the right one (cosine) is a near-copy and is skipped",
    )
    parser.add_argument("--epochs", type=int, default=1, help="BERT re-ranker epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--matcher-epochs", type=int, default=3)
    parser.add_argument("--matcher-batch-size", type=int, default=32)
    parser.add_argument("--matcher-learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128, help="tokens for a message and a reply together")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads for torch (fine-tuning and sentence embeddings); NumPy and scikit-learn keep their "
        "own defaults (0 = torch default)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", default="artifacts")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(model, texts) -> np.ndarray:
    return model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def fine_tune_matcher(pairs: pd.DataFrame, val_df: pd.DataFrame, responses: list[str], args) -> tuple:
    """Each message is pulled towards its own reply and away from the other replies in its batch.
    Returns the model from the epoch with the best validation top-1 over the whole reply bank, and the history."""
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers

    model = SentenceTransformer(args.semantic_model, device="cpu")
    reply_ids = {reply: i for i, reply in enumerate(responses)}
    evaluator = InformationRetrievalEvaluator(
        queries=dict(enumerate(val_df["question"])),
        corpus=dict(enumerate(responses)),
        relevant_docs={i: {reply_ids[answer]} for i, answer in enumerate(val_df["answer"])},
        accuracy_at_k=[1],
        name="val",
        write_csv=False,
    )
    metric = "eval_val_cosine_accuracy@1"
    with tempfile.TemporaryDirectory() as checkpoints:
        training_args = SentenceTransformerTrainingArguments(
            output_dir=checkpoints,
            num_train_epochs=args.matcher_epochs,
            per_device_train_batch_size=args.matcher_batch_size,
            learning_rate=args.matcher_learning_rate,
            # A repeated reply in one batch would count as a wrong answer for its own message
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model=metric,
            use_cpu=True,
            seed=args.seed,
        )
        trainer = SentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=Dataset.from_pandas(pairs[["question", "answer"]], preserve_index=False),
            loss=MultipleNegativesRankingLoss(model),
            evaluator=evaluator,
        )
        trainer.train()
    history = [{"epoch": log["epoch"], "val_top1": log[metric]} for log in trainer.state.log_history if metric in log]
    logger.info("Matcher validation top-1 by epoch: %s", history)
    return trainer.model, {"history": history, "val_top1": trainer.state.best_metric}


def training_negatives(matcher, pairs: pd.DataFrame, args) -> list[list[str]]:
    """Wrong replies for each message: some the matcher ranks high and some picked at random, so closeness alone
    can't tell BERT which reply is right. Near-copies of the right reply are skipped; they are not really wrong.
    Use the matcher before fine-tuning: after it, the right reply is nearly always first, so every close reply
    in training would be a wrong one and BERT would learn that close means wrong."""
    replies = list(dict.fromkeys(pairs["answer"]))
    index = {reply: i for i, reply in enumerate(replies)}
    reply_embeddings = encode(matcher, replies)
    rng = np.random.default_rng(args.seed)
    negatives = []
    for start in range(0, len(pairs), 1000):
        chunk = pairs.iloc[start : start + 1000]
        similarity = encode(matcher, chunk["question"]) @ reply_embeddings.T
        for row, answer in zip(similarity, chunk["answer"], strict=True):
            right = index[answer]
            near_copy = reply_embeddings @ reply_embeddings[right] > args.near_copy
            near_copy[right] = True
            hard = [i for i in np.argsort(-row)[: 2 * args.depth] if not near_copy[i]][: args.hard_negatives]
            drawn = rng.choice(len(replies), size=min(len(replies), 4 * args.random_negatives + 4), replace=False)
            random_ones = [i for i in drawn if not near_copy[i] and i not in hard][: args.random_negatives]
            negatives.append([replies[i] for i in hard + random_ones])
    return negatives


def fine_tune_reranker(pairs: pd.DataFrame, negatives: list[list[str]], args) -> tuple:
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    rows = {"question": [], "reply": [], "label": []}
    for question, answer, wrong in zip(pairs["question"], pairs["answer"], negatives, strict=True):
        rows["question"] += [question] * (1 + len(wrong))
        rows["reply"] += [answer, *wrong]
        rows["label"] += [1.0] + [0.0] * len(wrong)

    # A new one-output head on top of BERT, so the "weights newly initialized" warning is expected
    reranker = CrossEncoder(args.model_name, num_labels=1, max_length=args.max_length, device="cpu")
    logger.info("Re-ranker: %d message-reply pairs", len(rows["label"]))
    started = time.time()
    with tempfile.TemporaryDirectory() as checkpoints:
        training_args = CrossEncoderTrainingArguments(
            output_dir=checkpoints,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_steps=0.1,
            weight_decay=0.01,
            save_strategy="no",
            use_cpu=True,
            seed=args.seed,
        )
        CrossEncoderTrainer(
            model=reranker,
            args=training_args,
            train_dataset=Dataset.from_dict(rows),
            loss=BinaryCrossEntropyLoss(reranker),
        ).train()
    minutes = round((time.time() - started) / 60, 2)
    logger.info("Re-ranker trained in %.1f minutes", minutes)
    return reranker, {"pairs": len(rows["label"]), "epochs": args.epochs, "minutes": minutes}


def save_splits(splits_dir: Path, splits: dict) -> None:
    """Write each split's pairs to <name>.csv, so evaluate.py scores exactly the held-out messages."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(splits_dir / f"{name}.csv", index=False)


def choose_rule_on_validation(matcher, reranker, val_df, responses: list[str], depth: int) -> tuple:
    embeddings = encode(matcher, responses)
    scored = [score_message(matcher, reranker, embeddings, responses, q, depth) for q in val_df["question"]]
    reply_ids = {reply: i for i, reply in enumerate(responses)}
    results = compare_rules(scored, [reply_ids[a] for a in val_df["answer"]])
    for result in results:
        logger.info("validation %-28s top-1 %.3f  MRR@10 %.3f", result["label"], result["top1"], result["mrr10"])
    rule = choose_rule(results)
    logger.info("The app will use: %s", rule_label(rule))
    return rule, results


def main(argv=None) -> None:
    args = parse_args(argv)
    configure_logging()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    set_seed(args.seed)

    config = ModelConfig(artifacts_dir=args.artifacts_dir)

    all_pairs = load_all_pairs(args.data_file)
    sample = all_pairs.head(args.n_pairs) if args.n_pairs else all_pairs
    train_df, val_df, test_df = split_by_conversation(sample, seed=args.seed)
    splits = {"train": train_df, "val": val_df, "test": test_df}
    save_splits(Path(args.artifacts_dir) / "splits", splits)
    extra = extra_training_pairs(all_pairs, sample, args.extra_pairs)
    train_pairs = pd.concat([train_df, extra], ignore_index=True)
    logger.info("Pairs: %d train (+%d extra), %d val, %d test", len(train_df), len(extra), len(val_df), len(test_df))

    responses = list(dict.fromkeys(pd.concat([train_df["answer"], val_df["answer"], test_df["answer"]])))
    Path(config.replies_path).write_text(json.dumps(responses, ensure_ascii=False), encoding="utf-8")

    from sentence_transformers import SentenceTransformer

    negatives = training_negatives(SentenceTransformer(args.semantic_model, device="cpu"), train_pairs, args)
    matcher, matcher_summary = fine_tune_matcher(train_pairs, val_df, responses, args)
    np.save(config.embeddings_path, encode(matcher, responses))
    matcher.save(config.semantic_model_path)

    reranker, reranker_summary = fine_tune_reranker(train_pairs, negatives, args)
    reranker.save(config.reranker_path)

    rule, validation = choose_rule_on_validation(matcher, reranker, val_df, responses, args.depth)
    settings = {"rule": rule, "depth": args.depth, "max_length": args.max_length, "validation": validation}
    Path(config.settings_path).write_text(json.dumps(settings, indent=1), encoding="utf-8")

    training_config = {
        **vars(args),
        "version": __version__,
        "dataset": args.data_file or DATASET_NAME,
        "n_pairs": len(sample),
        "extra_pairs": len(extra),
        "split_pairs": {name: len(frame) for name, frame in splits.items()},
        "responses_in_bank": len(responses),
        "matcher": matcher_summary,
        "reranker": reranker_summary,
    }
    (Path(args.artifacts_dir) / "training_config.json").write_text(json.dumps(training_config, indent=2))
    logger.info("Done. Next: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
