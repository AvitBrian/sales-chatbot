from __future__ import annotations

import json

import pandas as pd

from salesbot.data import conversations_to_pairs, extra_training_pairs, load_all_pairs, split_by_conversation


def _conversations(n=20):
    return [
        {
            "0": f"Customer: question {c} a",
            "1": f"Salesman: answer {c} a",
            "2": f"Customer: question {c} b",
            "3": f"Salesman: answer {c} b",
            "4": "Customer: trailing turn without reply",
        }
        for c in range(n)
    ]


def test_pairs_strip_speakers_and_skip_unpaired_turns():
    pairs = conversations_to_pairs(_conversations(2))
    assert len(pairs) == 4
    assert pairs.loc[0, "question"] == "question 0 a"
    assert pairs.loc[0, "answer"] == "answer 0 a"
    assert list(pairs["conversation_id"]) == [0, 0, 1, 1]


def test_split_keeps_each_conversation_in_one_split():
    pairs = conversations_to_pairs(_conversations(40))
    train, val, test = split_by_conversation(pairs, seed=1)
    ids = [set(frame["conversation_id"]) for frame in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(pairs)
    pd.testing.assert_frame_equal(test, split_by_conversation(pairs, seed=1)[2])


def test_load_pairs_from_local_json_lines(tmp_path):
    path = tmp_path / "conversations.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in _conversations(5)))
    assert len(load_all_pairs(str(path))) == 10


def test_extra_pairs_skip_conversations_in_the_sample():
    pairs = conversations_to_pairs(_conversations(6))  # two pairs per conversation
    sample = pairs.head(3)  # all of conversation 0 and the first pair of conversation 1
    extra = extra_training_pairs(pairs, sample, limit=3)
    assert list(extra["conversation_id"]) == [2, 2, 3]
