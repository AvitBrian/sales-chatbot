from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}_args", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "flag, value, message",
    [
        ("--batch-size", "0", "must be at least 1"),
        ("--epochs", "0", "must be at least 1"),
        ("--max-length", "4", "must be at least 8"),
        ("--n-pairs", "-1", "must be at least 0"),
        ("--threads", "-2", "must be at least 0"),
        ("--seed", "-1", "must be at least 0"),
        ("--learning-rate", "0", "must be greater than 0"),
        ("--depth", "1", "must be at least 2"),
        ("--hard-negatives", "0", "must be at least 1"),
        ("--random-negatives", "-1", "must be at least 0"),
        ("--extra-pairs", "-1", "must be at least 0"),
        ("--matcher-epochs", "-1", "must be at least 0"),
        ("--matcher-batch-size", "1", "must be at least 2"),
        ("--matcher-learning-rate", "0", "must be greater than 0"),
    ],
)
def test_train_rejects_values_out_of_range(flag, value, message, capsys):
    with pytest.raises(SystemExit):
        _load_script("train").parse_args([flag, value])
    assert f"argument {flag}: {message}" in capsys.readouterr().err


def test_train_accepts_zero_where_it_means_all_or_default():
    args = _load_script("train").parse_args(["--n-pairs", "0", "--threads", "0", "--seed", "0"])
    assert (args.n_pairs, args.threads, args.seed) == (0, 0, 0)


def test_train_defaults():
    args = _load_script("train").parse_args([])
    assert (args.n_pairs, args.extra_pairs, args.depth) == (500, 5000, 10)
    assert (args.hard_negatives, args.random_negatives) == (2, 1)
    assert (args.epochs, args.batch_size, args.learning_rate) == (1, 16, 2e-5)
    assert (args.matcher_epochs, args.matcher_batch_size, args.matcher_learning_rate) == (3, 32, 2e-5)
    assert (args.max_length, args.threads, args.seed) == (128, 0, 42)


def test_train_rejects_text_where_a_number_is_needed(capsys):
    with pytest.raises(SystemExit):
        _load_script("train").parse_args(["--epochs", "six"])
    assert "argument --epochs: 'six' is not a number" in capsys.readouterr().err


def test_evaluate_rejects_top_k_of_zero(capsys):
    with pytest.raises(SystemExit):
        _load_script("evaluate").parse_args(["--top-k", "0"])
    assert "argument --top-k: must be at least 1" in capsys.readouterr().err
