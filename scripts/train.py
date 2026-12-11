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
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salesbot import __version__, configure_logging  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.data import (  # noqa: E402
    build_label_mapping,
    load_pairs,
    save_label_mapping,
    split_by_conversation,
)
from salesbot.preprocessing import TextPreprocessor  # noqa: E402

logger = logging.getLogger("train")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="bert-base-uncased", help="Hugging Face model or local folder")
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--data-file", help="local CSV/JSON Lines copy of the dataset (columns '0'..'19')")
    parser.add_argument("--n-pairs", type=int, default=500, help="use the first N pairs; 0 = all")
    parser.add_argument("--epochs", type=_positive_int, default=6, help="fixed number of epochs; the last one is kept")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=ModelConfig().max_length)
    parser.add_argument(
        "--max-minutes", type=float, default=0, help="stop fine-tuning after this many minutes (0 = no limit)"
    )
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", default="artifacts")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_semantic_index(responses, model_name: str, config: ModelConfig) -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    embeddings = model.encode(responses, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(config.embeddings_path, np.asarray(embeddings, dtype=np.float32))
    model.save(config.semantic_model_path)
    logger.info("Saved %d reply embeddings and the sentence model", len(responses))


def _batches(encodings, labels, batch_size: int, shuffle: bool, generator):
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
        for batch, y in _batches(encodings, labels, batch_size, False, None):
            logits = model(**batch).logits
            total += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
            ranked = logits.topk(min(k, logits.shape[-1]), dim=-1).indices
            top1 += (ranked[:, 0] == y).sum().item()
            topk += (ranked == y.unsqueeze(-1)).any(-1).sum().item()
    n = len(labels)
    return {"rows": n, "loss": round(total / n, 4), "top1": round(top1 / n, 4), f"top{k}": round(topk / n, 4)}


def fine_tune(train_df, val_df, mapping, args, config: ModelConfig) -> dict:
    """Fine-tune the classifier: every reply in the bank is one class."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # A new classification head with one output per reply (ignore any head the checkpoint already has)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(mapping), ignore_mismatched_sizes=True
    )

    def encode(frame):
        texts = [TextPreprocessor.prepare_query(q) for q in frame["question"]]
        enc = tokenizer(texts, truncation=True, padding=True, max_length=args.max_length, return_tensors="pt")
        enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        return enc, torch.tensor([mapping[a] for a in frame["answer"]], dtype=torch.long)

    train_enc, train_y = encode(train_df)
    val_enc, val_y = encode(val_df)

    steps_per_epoch = math.ceil(len(train_y) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    # Warm up over 10% of the steps; a fixed step count can exceed a short run and keep the learning rate low
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    generator = torch.Generator().manual_seed(args.seed)

    # Almost every validation reply is missing from the training split, so validation loss
    # cannot choose an epoch: train for a fixed number of epochs and keep the last one.
    seen = torch.tensor([label in set(train_y.tolist()) for label in val_y.tolist()], dtype=torch.bool)
    val_seen_enc = {k: v[seen] for k, v in val_enc.items()}
    val_seen_y = val_y[seen]
    logger.info("%d of %d validation replies also occur in training", int(seen.sum()), len(val_y))

    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch, y in _batches(train_enc, train_y, args.batch_size, True, generator):
            loss = torch.nn.functional.cross_entropy(model(**batch).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item() * len(y)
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
        if args.max_minutes and minutes >= args.max_minutes:
            logger.info("Stopping after %.1f minutes (--max-minutes)", minutes)
            break

    Path(config.model_path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.model_path)
    tokenizer.save_pretrained(config.model_path)
    return {"history": history, "epochs_run": len(history), "minutes": round((time.time() - started) / 60, 2)}


def main(argv=None) -> None:
    args = parse_args(argv)
    configure_logging()
    if args.threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
        import torch

        torch.set_num_threads(args.threads)
    set_seed(args.seed)

    config = ModelConfig(artifacts_dir=args.artifacts_dir, max_length=args.max_length)
    root = Path(args.artifacts_dir)
    (root / "splits").mkdir(parents=True, exist_ok=True)

    # No conversation is shared between splits
    pairs = load_pairs(args.data_file, args.n_pairs or None)
    train_df, val_df, test_df = split_by_conversation(pairs, seed=args.seed)
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        frame.to_csv(root / "splits" / f"{name}.csv", index=False)
    logger.info("Pairs: %d train, %d val, %d test", len(train_df), len(val_df), len(test_df))

    # The reply bank: every distinct reply in all splits
    mapping = build_label_mapping(list(train_df["answer"]) + list(val_df["answer"]) + list(test_df["answer"]))
    save_label_mapping(mapping, config.label_mapping_path)
    responses = sorted(mapping, key=mapping.get)

    build_semantic_index(responses, args.semantic_model, config)

    result = fine_tune(train_df, val_df, mapping, args, config)

    training_config = {
        "version": __version__,
        "model_name": args.model_name,
        "semantic_model": args.semantic_model,
        "dataset": args.data_file or "goendalf666/sales-conversations",
        "n_pairs": len(pairs),
        "split_pairs": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "responses_in_bank": len(mapping),
        "classes_seen_in_training": int(train_df["answer"].nunique()),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        **result,
    }
    with open(Path(config.model_path) / "training_config.json", "w", encoding="utf-8") as file:
        json.dump(training_config, file, indent=2)
    logger.info("Done after %d epochs. Next: python scripts/evaluate.py", result["epochs_run"])


if __name__ == "__main__":
    main()
