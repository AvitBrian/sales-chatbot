"""Prepare the data, fine-tune the matcher, then fine-tune BERT to re-rank the matcher's shortlist.

Usage (from the repository root):
    python scripts/train.py                                # about 75 minutes on a laptop CPU
    python scripts/train.py --extra-pairs 0 --hard-negatives 1  # a quick run on the 500-pair sample alone

Writes to artifacts/:
    splits/{train,val,test}.csv     the pairs in each split (split by conversation)
    label_mapping.json              reply text -> reply ID (every reply in all splits)
    response_embeddings.npy         matcher embedding of every reply, row i = reply ID i
    sentence_model/                 the fine-tuned matcher
    reranker/                       BERT fine-tuned to score how well a reply answers a message
    reranker.json                   the shortlist size and the rule, chosen on validation, for combining the two
    training_config.json            the settings and history of this run
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salesbot import __version__, configure_logging  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.data import (  # noqa: E402
    DATASET_NAME,
    build_label_mapping,
    extra_training_pairs,
    load_all_pairs,
    save_label_mapping,
    split_by_conversation,
)
from salesbot.evaluation import choose_rule, compare_rules, rule_label  # noqa: E402
from salesbot.models import responses_from_mapping  # noqa: E402

logger = logging.getLogger("train")


def _at_least(minimum, cast=int):
    def parse(text: str):
        try:
            number = cast(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return number

    return parse


def _above_zero(text: str) -> float:
    try:
        number = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="bert-base-uncased", help="Hugging Face model or local folder")
    parser.add_argument("--semantic-model", default="sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
    parser.add_argument("--data-file", help="local CSV/JSON Lines copy of the dataset (columns '0'..'19')")
    parser.add_argument("--n-pairs", type=_at_least(0), default=500, help="pairs to split; 0 = all")
    parser.add_argument(
        "--extra-pairs",
        type=_at_least(0),
        default=5000,
        help="more training pairs from conversations outside those splits (0 = none)",
    )
    parser.add_argument("--depth", type=_at_least(2), default=10, help="how many replies the matcher shortlists")
    parser.add_argument(
        "--hard-negatives", type=_at_least(1), default=2, help="wrong replies close in meaning, per training message"
    )
    parser.add_argument(
        "--random-negatives", type=_at_least(0), default=1, help="wrong replies picked at random, per training message"
    )
    parser.add_argument(
        "--near-copy",
        type=_above_zero,
        default=0.9,
        help="a wrong reply this similar to the right one (cosine) is a near-copy and is skipped",
    )
    parser.add_argument("--epochs", type=_at_least(1), default=1, help="BERT re-ranker epochs")
    parser.add_argument("--batch-size", type=_at_least(1), default=16)
    parser.add_argument("--learning-rate", type=_above_zero, default=2e-5)
    parser.add_argument("--matcher-epochs", type=_at_least(0), default=3, help="0 = use the matcher as downloaded")
    parser.add_argument("--matcher-batch-size", type=_at_least(2), default=32)
    parser.add_argument("--matcher-learning-rate", type=_above_zero, default=2e-5)
    parser.add_argument("--max-length", type=_at_least(8), default=ModelConfig().max_length)
    parser.add_argument(
        "--threads",
        type=_at_least(0),
        default=0,
        help="CPU threads for torch (fine-tuning and sentence embeddings); NumPy and scikit-learn keep their "
        "own defaults (0 = torch default)",
    )
    parser.add_argument("--seed", type=_at_least(0), default=42)
    parser.add_argument("--artifacts-dir", default="artifacts")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(model, texts) -> np.ndarray:
    embeddings = model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embeddings, dtype=np.float32)


def matcher_top1(model, questions, bank, gold) -> float:
    similarity = encode(model, questions) @ encode(model, bank).T
    return round(float(np.mean(similarity.argmax(1) == np.asarray(gold))), 4)


def fine_tune_matcher(pairs: pd.DataFrame, val_df: pd.DataFrame, bank: list, mapping: dict, args) -> tuple:
    """Each message is pulled towards its own reply and away from the other replies in its batch.
    Returns the model with the best validation top-1 (the untrained model counts) and the history."""
    import torch
    from sentence_transformers import SentenceTransformer, losses

    model = SentenceTransformer(args.semantic_model, device="cpu")
    loss_fn = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.matcher_learning_rate)
    gold = [mapping[a] for a in val_df["answer"]]
    rng = np.random.default_rng(args.seed)

    best = matcher_top1(model, val_df["question"], bank, gold)
    best_state, best_epoch = None, 0
    history = [{"epoch": 0, "val_top1": best}]
    for epoch in range(1, args.matcher_epochs + 1):
        model.train()
        order = rng.permutation(len(pairs))
        for start in range(0, len(order), args.matcher_batch_size):
            # A repeated reply in one batch would count as a wrong answer for its own message
            rows = pairs.iloc[order[start : start + args.matcher_batch_size]].drop_duplicates("answer")
            if len(rows) < 2:
                continue
            features = [model.tokenize(list(rows["question"])), model.tokenize(list(rows["answer"]))]
            loss = loss_fn(features, None)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        score = matcher_top1(model, val_df["question"], bank, gold)
        history.append({"epoch": epoch, "val_top1": score})
        logger.info("matcher epoch %d: validation top-1 %.3f", epoch, score)
        if score > best:
            best, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"history": history, "best_epoch": best_epoch, "val_top1": best}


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
        for row, answer in zip(similarity, chunk["answer"]):
            right = index[answer]
            near_copy = reply_embeddings @ reply_embeddings[right] > args.near_copy
            near_copy[right] = True
            hard = [i for i in np.argsort(-row)[: 2 * args.depth] if not near_copy[i]][: args.hard_negatives]
            drawn = rng.choice(len(replies), size=min(len(replies), 4 * args.random_negatives + 4), replace=False)
            random_ones = [i for i in drawn if not near_copy[i] and i not in hard][: args.random_negatives]
            negatives.append([replies[i] for i in hard + random_ones])
    return negatives


def fine_tune_reranker(pairs: pd.DataFrame, negatives: list[list[str]], args) -> tuple:
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    examples = []
    for question, answer, wrong in zip(pairs["question"], pairs["answer"], negatives):
        examples.append(InputExample(texts=[question, answer], label=1.0))
        examples.extend(InputExample(texts=[question, w], label=0.0) for w in wrong)

    # A new one-output head on top of BERT, so the "weights newly initialized" warning is expected
    reranker = CrossEncoder(args.model_name, num_labels=1, max_length=args.max_length, device="cpu")
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    steps = math.ceil(len(examples) / args.batch_size) * args.epochs
    logger.info("Re-ranker: %d message-reply pairs, %d steps", len(examples), steps)
    started = time.time()
    reranker.fit(
        train_dataloader=loader,
        epochs=args.epochs,
        warmup_steps=int(0.1 * steps),
        optimizer_params={"lr": args.learning_rate},
        show_progress_bar=False,
    )
    minutes = round((time.time() - started) / 60, 2)
    logger.info("Re-ranker trained in %.1f minutes", minutes)
    return reranker, {"pairs": len(examples), "epochs": args.epochs, "minutes": minutes}


def save_splits(splits_dir: Path, splits: dict) -> None:
    """Write each split's pairs to <name>.csv, so evaluate.py scores exactly the held-out messages."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(splits_dir / f"{name}.csv", index=False)


def score_messages(matcher, reranker, questions, responses: list, depth: int) -> list[tuple]:
    """(similarity, shortlist, re-ranker scores) per message, as the app computes them."""
    similarity = encode(matcher, questions) @ encode(matcher, responses).T
    scored = []
    for question, row in zip(questions, similarity):
        shortlist = np.argsort(-row, kind="stable")[:depth]
        pairs = [(question, responses[i]) for i in shortlist]
        scores = np.asarray(reranker.predict(pairs, show_progress_bar=False), dtype=np.float32)
        scored.append((row, shortlist, scores))
    return scored


def choose_rule_on_validation(matcher, reranker, val_df, responses, mapping, depth: int) -> tuple:
    scored = score_messages(matcher, reranker, val_df["question"], responses, depth)
    results = compare_rules(scored, [mapping[a] for a in val_df["answer"]])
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

    config = ModelConfig(artifacts_dir=args.artifacts_dir, max_length=args.max_length)

    all_pairs = load_all_pairs(args.data_file)
    sample = all_pairs.head(args.n_pairs).reset_index(drop=True) if args.n_pairs else all_pairs
    train_df, val_df, test_df = split_by_conversation(sample, seed=args.seed)
    splits = {"train": train_df, "val": val_df, "test": test_df}
    save_splits(Path(args.artifacts_dir) / "splits", splits)
    extra = extra_training_pairs(all_pairs, sample, args.extra_pairs)
    train_pairs = pd.concat([train_df, extra], ignore_index=True)
    logger.info("Pairs: %d train (+%d extra), %d val, %d test", len(train_df), len(extra), len(val_df), len(test_df))

    mapping = build_label_mapping(list(train_df["answer"]) + list(val_df["answer"]) + list(test_df["answer"]))
    save_label_mapping(mapping, config.label_mapping_path)
    responses = responses_from_mapping(mapping)

    from sentence_transformers import SentenceTransformer

    negatives = training_negatives(SentenceTransformer(args.semantic_model, device="cpu"), train_pairs, args)
    matcher, matcher_summary = fine_tune_matcher(train_pairs, val_df, responses, mapping, args)
    np.save(config.embeddings_path, encode(matcher, responses))
    matcher.save(config.semantic_model_path)

    reranker, reranker_summary = fine_tune_reranker(train_pairs, negatives, args)
    reranker.save(config.reranker_path)

    rule, validation = choose_rule_on_validation(matcher, reranker, val_df, responses, mapping, args.depth)
    settings = {"rule": rule, "depth": args.depth, "max_length": args.max_length, "validation": validation}
    Path(config.settings_path).write_text(json.dumps(settings, indent=1), encoding="utf-8")

    training_config = {
        "version": __version__,
        "model_name": args.model_name,
        "semantic_model": args.semantic_model,
        "dataset": args.data_file or DATASET_NAME,
        "n_pairs": len(sample),
        "extra_pairs": len(extra),
        "split_pairs": {name: len(frame) for name, frame in splits.items()},
        "responses_in_bank": len(mapping),
        "depth": args.depth,
        "hard_negatives": args.hard_negatives,
        "random_negatives": args.random_negatives,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        "matcher": matcher_summary,
        "reranker": reranker_summary,
    }
    (Path(args.artifacts_dir) / "training_config.json").write_text(json.dumps(training_config, indent=2))
    logger.info("Done. Next: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
