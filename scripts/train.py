"""Prepare the data, fine-tune the classifier and build the semantic-search index.

Usage (from the repository root):
    python scripts/train.py                              # bert-base-uncased, 6 epochs
    python scripts/train.py --model-name distilbert-base-uncased --epochs 3   # faster on a laptop CPU

Writes to artifacts/:
    splits/{train,val,test}.csv     the pairs in each split (split by conversation)
    label_mapping.json              reply text -> class ID (every reply in all splits)
    response_embeddings.npy         sentence embedding of every reply, row i = class ID i
    sentence_model/                 the sentence-transformer used for semantic search
    classifier/                     fine-tuned classifier, tokenizer, training_config.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salesbot import __version__, configure_logging  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.data import (  # noqa: E402
    DATASET_NAME,
    build_label_mapping,
    load_pairs,
    save_label_mapping,
    split_by_conversation,
)
from salesbot.models import responses_from_mapping  # noqa: E402
from salesbot.preprocessing import TextPreprocessor  # noqa: E402

logger = logging.getLogger("train")


def _positive_int(value: str) -> int:
    """argparse type for options that must be at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _non_negative_int(value: str) -> int:
    """argparse type for options where 0 has a meaning (all, default) and negatives do not."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def _positive_float(value: str) -> float:
    """argparse type for options that must be above 0."""
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def _non_negative_float(value: str) -> float:
    """argparse type for options where 0 means "no limit" and negatives have no meaning."""
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="bert-base-uncased", help="Hugging Face model or local folder")
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--data-file", help="local CSV/JSON Lines copy of the dataset (columns '0'..'19')")
    parser.add_argument("--n-pairs", type=_non_negative_int, default=500, help="use the first N pairs; 0 = all")
    parser.add_argument("--epochs", type=_positive_int, default=6, help="fixed number of epochs; the last one is kept")
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument("--learning-rate", type=_positive_float, default=5e-5)
    parser.add_argument("--max-length", type=_positive_int, default=ModelConfig().max_length)
    parser.add_argument(
        "--max-minutes",
        type=_non_negative_float,
        default=0,
        help="stop fine-tuning after the epoch that passes this many minutes (0 = no limit)",
    )
    parser.add_argument(
        "--threads",
        type=_non_negative_int,
        default=0,
        help="CPU threads for torch (fine-tuning and sentence embeddings); NumPy and scikit-learn keep their "
        "own defaults (0 = torch default)",
    )
    parser.add_argument("--seed", type=_non_negative_int, default=42)
    parser.add_argument("--artifacts-dir", default="artifacts")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch so a run can be repeated."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_semantic_index(responses, model_name: str, config: ModelConfig) -> None:
    """Embed every reply with the sentence model and save both the embeddings and the model."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    embeddings = model.encode(responses, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(config.embeddings_path, np.asarray(embeddings, dtype=np.float32))
    model.save(config.semantic_model_path)
    logger.info("Saved %d reply embeddings and the sentence model", len(responses))


def _batches(encodings, labels, batch_size: int, shuffle: bool, generator):
    """Yield (inputs, labels) batches; with shuffle, a new order from `generator` every call.

    Kept by hand rather than torch's DataLoader: DataLoader draws extra numbers from the generator,
    which would change the shuffle order and so the trained model.
    """
    import torch

    order = torch.randperm(len(labels), generator=generator) if shuffle else torch.arange(len(labels))
    for start in range(0, len(labels), batch_size):
        idx = order[start : start + batch_size]
        yield {k: v[idx] for k, v in encodings.items()}, labels[idx]


def evaluate_split(model, encodings, labels, batch_size: int, k: int = 5) -> dict:
    """Cross-entropy, top-1 and top-k accuracy on one split (empty split -> None values)."""
    import torch

    if len(labels) == 0:
        return {"rows": 0, "loss": None, "top1": None, f"top{k}": None}
    model.eval()
    total, top1, topk = 0.0, 0, 0
    with torch.no_grad():
        for batch, y in _batches(encodings, labels, batch_size, shuffle=False, generator=None):
            logits = model(**batch).logits
            total += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
            ranked = logits.topk(min(k, logits.shape[-1]), dim=-1).indices
            top1 += (ranked[:, 0] == y).sum().item()
            topk += (ranked == y.unsqueeze(-1)).any(-1).sum().item()
    n = len(labels)
    return {"rows": n, "loss": round(total / n, 4), "top1": round(top1 / n, 4), f"top{k}": round(topk / n, 4)}


def encode_pairs(tokenizer, frame, mapping, max_length: int):
    """Tokenise the cleaned customer messages and look up the class ID of each reply."""
    import torch

    texts = [TextPreprocessor.prepare_query(q) for q in frame["question"]]
    encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    encodings = {k: v for k, v in encodings.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    labels = torch.tensor([mapping[a] for a in frame["answer"]], dtype=torch.long)
    return encodings, labels


def rows_with_training_labels(encodings, labels, train_labels):
    """Keep only the rows whose reply also occurs in the training split."""
    import torch

    known = set(train_labels.tolist())
    seen = torch.tensor([label in known for label in labels.tolist()], dtype=torch.bool)
    return {k: v[seen] for k, v in encodings.items()}, labels[seen]


def train_one_epoch(model, batches, optimizer, scheduler) -> float:
    """One pass over the training batches; returns the loss summed over all examples."""
    import torch

    model.train()
    running = 0.0
    for batch, y in batches:
        loss = torch.nn.functional.cross_entropy(model(**batch).logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running += loss.item() * len(y)
    return running


def fine_tune(train_df, val_df, mapping, args, config: ModelConfig) -> dict:
    """Fine-tune the classifier: every reply in the bank is one class."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # A new classification head with one output per reply (ignore any head the checkpoint already has)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(mapping), ignore_mismatched_sizes=True
    )

    train_enc, train_y = encode_pairs(tokenizer, train_df, mapping, args.max_length)
    val_enc, val_y = encode_pairs(tokenizer, val_df, mapping, args.max_length)

    steps_per_epoch = math.ceil(len(train_y) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    # Warm up over 10% of the steps; a fixed step count can exceed a short run and keep the learning rate low
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    generator = torch.Generator().manual_seed(args.seed)

    # Almost every validation reply is missing from the training split, so validation loss
    # cannot choose an epoch: train for a fixed number of epochs and keep the last one.
    val_seen_enc, val_seen_y = rows_with_training_labels(val_enc, val_y, train_y)
    logger.info("%d of %d validation replies also occur in training", len(val_seen_y), len(val_y))

    history = []
    stopped_by_time_limit = False
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        batches = _batches(train_enc, train_y, args.batch_size, shuffle=True, generator=generator)
        running = train_one_epoch(model, batches, optimizer, scheduler)
        minutes = (time.time() - started) / 60
        record = {
            "epoch": epoch,
            "train_loss": round(running / len(train_y), 4),
            "train": evaluate_split(model, train_enc, train_y, args.batch_size),
            "val_seen_replies": evaluate_split(model, val_seen_enc, val_seen_y, args.batch_size),
            "minutes": round(minutes, 2),
        }
        history.append(record)
        logger.info(
            "epoch %d: train loss %.3f, train top-1 %.3f, val top-5 on seen replies %s (%.1f min)",
            epoch,
            record["train_loss"],
            record["train"]["top1"],
            record["val_seen_replies"]["top5"],
            minutes,
        )
        if args.max_minutes and minutes >= args.max_minutes and epoch < args.epochs:
            # The learning-rate schedule was planned for all requested epochs, so it has not decayed to zero yet
            stopped_by_time_limit = True
            logger.warning(
                "Stopped after %d of %d epochs: --max-minutes %g reached after %.1f minutes. The learning-rate "
                "schedule did not finish, so this classifier is not what a full run would give.",
                epoch,
                args.epochs,
                args.max_minutes,
                minutes,
            )
            break

    Path(config.model_path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.model_path)
    tokenizer.save_pretrained(config.model_path)
    return {
        "history": history,
        "epochs_run": len(history),
        "stopped_by_time_limit": stopped_by_time_limit,
        "minutes": round((time.time() - started) / 60, 2),
    }


def save_splits(splits_dir: Path, splits: dict) -> None:
    """Write each split's pairs to <name>.csv, so evaluate.py scores exactly the held-out messages."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(splits_dir / f"{name}.csv", index=False)


def training_summary(args, pairs, splits: dict, mapping: dict, result: dict) -> dict:
    """Settings and results of the run, saved as classifier/training_config.json."""
    return {
        "version": __version__,
        "model_name": args.model_name,
        "semantic_model": args.semantic_model,
        "dataset": args.data_file or DATASET_NAME,
        "n_pairs": len(pairs),
        "split_pairs": {name: len(frame) for name, frame in splits.items()},
        "responses_in_bank": len(mapping),
        "classes_seen_in_training": int(splits["train"]["answer"].nunique()),
        "epochs_requested": args.epochs,
        "epochs": result["epochs_run"],  # shown on the Performance page
        "max_minutes": args.max_minutes,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        **result,
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    configure_logging()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    set_seed(args.seed)

    config = ModelConfig(artifacts_dir=args.artifacts_dir, max_length=args.max_length)

    # No conversation is shared between splits
    pairs = load_pairs(args.data_file, args.n_pairs or None)
    train_df, val_df, test_df = split_by_conversation(pairs, seed=args.seed)
    splits = {"train": train_df, "val": val_df, "test": test_df}
    save_splits(Path(args.artifacts_dir) / "splits", splits)
    logger.info("Pairs: %d train, %d val, %d test", len(train_df), len(val_df), len(test_df))

    # The reply bank: every distinct reply in all splits
    mapping = build_label_mapping(list(train_df["answer"]) + list(val_df["answer"]) + list(test_df["answer"]))
    save_label_mapping(mapping, config.label_mapping_path)
    responses = responses_from_mapping(mapping)

    build_semantic_index(responses, args.semantic_model, config)

    result = fine_tune(train_df, val_df, mapping, args, config)

    training_config = training_summary(args, pairs, splits, mapping, result)
    with open(Path(config.model_path) / "training_config.json", "w", encoding="utf-8") as file:
        json.dump(training_config, file, indent=2)
    if result["stopped_by_time_limit"]:
        logger.warning("Training was cut short by --max-minutes; training_config.json records this.")
    logger.info("Done after %d epochs. Next: python scripts/evaluate.py", result["epochs_run"])


if __name__ == "__main__":
    main()
