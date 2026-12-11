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
        ("--max-length", "-5", "must be at least 1"),
        ("--n-pairs", "-1", "must be at least 0"),
        ("--threads", "-2", "must be at least 0"),
        ("--seed", "-1", "must be at least 0"),
        ("--max-minutes", "-0.5", "must be at least 0"),
        ("--learning-rate", "0", "must be greater than 0"),
    ],
)
def test_train_rejects_values_out_of_range(flag, value, message, capsys):
    with pytest.raises(SystemExit):
        _load_script("train").parse_args([flag, value])
    assert f"argument {flag}: {message}" in capsys.readouterr().err


def test_train_accepts_zero_where_it_means_all_or_default():
    args = _load_script("train").parse_args(["--n-pairs", "0", "--threads", "0", "--max-minutes", "0", "--seed", "0"])
    assert (args.n_pairs, args.threads, args.max_minutes, args.seed) == (0, 0, 0.0, 0)


def test_train_defaults_are_unchanged():
    args = _load_script("train").parse_args([])
    assert (args.n_pairs, args.epochs, args.batch_size, args.learning_rate) == (500, 6, 8, 5e-5)
    assert (args.max_length, args.max_minutes, args.threads, args.seed) == (64, 0, 0, 42)


def test_train_rejects_text_where_a_number_is_needed(capsys):
    with pytest.raises(SystemExit):
        _load_script("train").parse_args(["--epochs", "six"])
    assert "argument --epochs: 'six' is not a number" in capsys.readouterr().err


def test_evaluate_rejects_top_k_of_zero(capsys):
    with pytest.raises(SystemExit):
        _load_script("evaluate").parse_args(["--top-k", "0"])
    assert "argument --top-k: must be at least 1" in capsys.readouterr().err
