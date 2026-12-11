"""Shared fixtures. No test downloads or loads a real model."""

from __future__ import annotations

import numpy as np
import pytest

from salesbot import create_app
from salesbot.config import ModelConfig
from salesbot.models import ModelManager, ResponsePredictor

RESPONSES = [
    "Of course! What do you need the laptop for?",
    "We have natural sleep aids that many customers like.",
    "Our insurance plans start at a low monthly price.",
    "Thanks for reaching out. How can I help today?",
]


class FakeModelManager(ModelManager):
    """A ModelManager whose load() fills in a tiny bank instead of reading files."""

    def __init__(self, config: ModelConfig, fail: str = ""):
        super().__init__(config)
        self.fail = fail
        self.load_calls = 0

    def _load_all(self) -> None:
        self.load_calls += 1
        if self.fail:
            from salesbot.models import ModelNotReady

            raise ModelNotReady(self.fail)
        self.label_mapping = {text: i for i, text in enumerate(RESPONSES)}
        self.responses = list(RESPONSES)
        self.response_embeddings = np.eye(len(RESPONSES), dtype=np.float32)


class FakePredictor(ResponsePredictor):
    """Fixed classifier probabilities and semantic scores, so every branch of the rule can be tested."""

    def __init__(self, manager, probs=(0.7, 0.1, 0.1, 0.1), scores=(0.8, 0.2, 0.1, 0.0)):
        super().__init__(manager)
        self.probs = np.array(probs, dtype=np.float32)
        self.scores = np.array(scores, dtype=np.float32)
        self.queries = []

    def _classifier_probs(self, text):
        self.queries.append(text)
        return self.probs

    def _semantic_scores(self, query):
        return self.scores


@pytest.fixture
def config(tmp_path):
    return ModelConfig(artifacts_dir=str(tmp_path / "artifacts"), top_k=2, max_input_chars=200)


@pytest.fixture
def predictor(config):
    return FakePredictor(FakeModelManager(config))


@pytest.fixture
def client(config, predictor):
    app = create_app(config=config, predictor=predictor)
    app.config["TESTING"] = True
    return app.test_client()
