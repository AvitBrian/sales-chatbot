from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

DATASET_NAME = "goendalf666/sales-conversations"
MAX_TURNS = 20  # the dataset stores each conversation as columns "0" .. "19"


def conversations_to_pairs(rows: Iterable[dict], max_turns: int = MAX_TURNS) -> pd.DataFrame:
    records = []
    for conversation_id, row in enumerate(rows):
        for i in range(0, max_turns, 2):
            customer = row.get(str(i))
            salesman = row.get(str(i + 1))
            if not isinstance(customer, str) or not isinstance(salesman, str):
                continue
            question = TextPreprocessor.strip_speaker(customer)
            answer = TextPreprocessor.strip_speaker(salesman)
            if question and answer:
                records.append(
                    {"conversation_id": conversation_id, "turn": i // 2, "question": question, "answer": answer}
                )
    return pd.DataFrame(records, columns=["conversation_id", "turn", "question", "answer"])


def load_conversations(data_file: str | None = None) -> list:
    if data_file:
        path = Path(data_file)
        if path.suffix == ".csv":
            frame = pd.read_csv(path, dtype=str)
        else:
            frame = pd.read_json(path, lines=True, dtype=str)
        frame.columns = [str(c) for c in frame.columns]  # pandas turns JSON keys "0".."19" into integers
        frame = frame.astype(object).where(frame.notna(), None)
        return frame.to_dict(orient="records")

    from datasets import load_dataset

    logger.info("Downloading %s from Hugging Face", DATASET_NAME)
    return list(load_dataset(DATASET_NAME, split="train"))


def load_all_pairs(data_file: str | None = None) -> pd.DataFrame:
    pairs = conversations_to_pairs(load_conversations(data_file))
    if pairs.empty:
        raise ValueError("no customer/salesperson pairs found; the data needs columns '0'..'19' with the turns")
    return pairs


def load_pairs(data_file: str | None = None, n_pairs: int | None = 500) -> pd.DataFrame:
    """Customer/salesperson pairs from the dataset, cut to the first n_pairs (None or 0 = all)."""
    pairs = load_all_pairs(data_file)
    if n_pairs:
        pairs = pairs.head(n_pairs).reset_index(drop=True)
    return pairs


def extra_training_pairs(all_pairs: pd.DataFrame, sample: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Up to `limit` more pairs for training, from conversations with no turn in the sample, so none of
    them shares a conversation with a validation or test message."""
    used = set(sample["conversation_id"])
    rest = all_pairs.iloc[len(sample) :]
    return rest[~rest["conversation_id"].isin(used)].head(max(limit, 0)).reset_index(drop=True)


def split_by_conversation(
    pairs: pd.DataFrame, seed: int = 42, val_size: float = 0.15, test_size: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 split in which every conversation lands in exactly one split."""
    held_out_size = val_size + test_size
    train_vs_rest = GroupShuffleSplit(n_splits=1, test_size=held_out_size, random_state=seed)
    train_idx, rest_idx = next(train_vs_rest.split(pairs, groups=pairs["conversation_id"]))
    rest = pairs.iloc[rest_idx]
    val_vs_test = GroupShuffleSplit(n_splits=1, test_size=test_size / held_out_size, random_state=seed)
    val_idx, test_idx = next(val_vs_test.split(rest, groups=rest["conversation_id"]))
    return (
        pairs.iloc[train_idx].reset_index(drop=True),
        rest.iloc[val_idx].reset_index(drop=True),
        rest.iloc[test_idx].reset_index(drop=True),
    )


def build_label_mapping(answers: Iterable[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for answer in answers:
        if isinstance(answer, str) and answer and answer not in mapping:
            mapping[answer] = len(mapping)
    return mapping


def save_label_mapping(mapping: dict[str, int], path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(mapping, file, ensure_ascii=False, indent=0)
