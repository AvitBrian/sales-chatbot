from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from salesbot import create_app
from salesbot.config import ModelConfig
from salesbot.models import ResponsePredictor

RESPONSES = [
    "Of course! What do you need the laptop for?",
    "We have natural sleep aids that many customers like.",
    "Our insurance plans start at a low monthly price.",
    "Thanks for reaching out. How can I help today?",
]


class FakeMatcher:
    """Every message gets the same similarities; with identity reply embeddings, encode returns them directly."""

    def __init__(self, similarities):
        self.similarities = np.array(similarities, dtype=np.float32)
        self.messages = []

    def encode(self, message, normalize_embeddings):
        self.messages.append(message)
        return self.similarities


class FakeReranker:
    def __init__(self, scores):
        self.scores = dict(zip(RESPONSES, scores, strict=True))

    def predict(self, pairs, show_progress_bar):
        return np.array([self.scores[reply] for _, reply in pairs], dtype=np.float32)


def fake_predictor(config, rule=None, similarities=(0.8, 0.2, 0.1, 0.0), rerank=(0.9, 0.1, 0.2, 0.3)):
    """A predictor with fixed scores and a shortlist of 3, so every branch of the rules can be tested."""
    manager = SimpleNamespace(
        config=config,
        responses=list(RESPONSES),
        rule=rule or {"name": "rerank"},
        depth=3,
        semantic_model=FakeMatcher(similarities),
        reranker=FakeReranker(rerank),
        response_embeddings=np.eye(len(RESPONSES), dtype=np.float32),
    )
    return ResponsePredictor(manager)


@pytest.fixture
def config(tmp_path):
    return ModelConfig(artifacts_dir=str(tmp_path / "artifacts"), top_k=2, max_input_chars=200)


@pytest.fixture
def client(config):
    return create_app(config=config, predictor=fake_predictor(config)).test_client()
