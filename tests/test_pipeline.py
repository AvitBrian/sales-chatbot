"""End-to-end train.py, evaluate.py and the real loaders on tiny models built here; nothing is downloaded."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sentence_transformers")

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ["laptop", "phone", "printer", "camera", "sleep aid", "insurance"]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_models(folder: Path, words: set) -> tuple:
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    folder.mkdir(parents=True)
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(words)]))
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    config = BertConfig(
        vocab_size=len(words) + 5,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    BertForSequenceClassification(config).save_pretrained(folder / "bert")
    tokenizer.save_pretrained(folder / "bert")
    BertModel(config).save_pretrained(folder / "base")
    tokenizer.save_pretrained(folder / "base")
    st = SentenceTransformer(
        modules=[models.Transformer(str(folder / "base"), max_seq_length=64), models.Pooling(16, "mean")], device="cpu"
    )
    st.save(str(folder / "st"))
    return folder / "bert", folder / "st"


def _data_and_models(tmp_path: Path) -> tuple:
    """A small conversations file and tiny models that know all of its words."""
    rows = []
    for c in range(24):
        row = {}
        for t in range(3):
            topic = TOPICS[(c + t) % len(TOPICS)]
            row[str(2 * t)] = f"Customer: I want a {topic} for work"
            row[str(2 * t + 1)] = f"Salesman: Our {topic} range suits work number {c} {t}"
        rows.append(row)
    data = tmp_path / "conversations.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    words = {w for r in rows for v in r.values() for w in v.lower().replace(":", " ").split()}
    bert, st = _tiny_models(tmp_path / "tiny", words)
    return data, bert, st


def test_train_evaluate_and_serve(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data, bert, st = _data_and_models(tmp_path)

    artifacts, figures = tmp_path / "artifacts", tmp_path / "figures"
    sys.path.insert(0, str(ROOT))
    _load_script("train").main(
        [
            "--model-name",
            str(bert),
            "--semantic-model",
            str(st),
            "--data-file",
            str(data),
            "--n-pairs",
            "0",
            "--epochs",
            "1",
            "--artifacts-dir",
            str(artifacts),
            "--threads",
            "1",
        ]
    )
    _load_script("evaluate").main(["--artifacts-dir", str(artifacts), "--figures-dir", str(figures)])

    metrics = json.loads((artifacts / "metrics.json").read_text())
    assert metrics["responses_in_bank"] == 72
    assert metrics["test_messages"] > 0
    assert (figures / "hit_rate.svg").exists() and (artifacts / "test_predictions.csv").exists()
    assert metrics["training"]["epochs"] == 1
    assert metrics["training"]["stopped_by_time_limit"] is False

    from salesbot.config import ModelConfig
    from salesbot.models import ModelManager, ResponsePredictor

    predictor = ResponsePredictor(ModelManager(ModelConfig(artifacts_dir=str(artifacts))))
    prediction = predictor.predict("Customer: do you have a laptop?")
    assert prediction.method in {"agreement", "classifier", "semantic"}
    assert prediction.response in predictor.model_manager.responses
    assert -1.0 <= prediction.similarity <= 1.0


def test_time_limit_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    data, bert, st = _data_and_models(tmp_path)
    artifacts = tmp_path / "artifacts"
    sys.path.insert(0, str(ROOT))
    # Any epoch takes longer than 0.000001 minutes, so training stops after the first of three
    _load_script("train").main(
        [
            "--model-name",
            str(bert),
            "--semantic-model",
            str(st),
            "--data-file",
            str(data),
            "--n-pairs",
            "0",
            "--epochs",
            "3",
            "--max-minutes",
            "0.000001",
            "--artifacts-dir",
            str(artifacts),
        ]
    )
    training = json.loads((artifacts / "classifier" / "training_config.json").read_text())
    assert training["stopped_by_time_limit"] is True
    assert (training["epochs"], training["epochs_run"], training["epochs_requested"]) == (1, 1, 3)
    assert training["max_minutes"] == 0.000001
