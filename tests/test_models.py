from __future__ import annotations

import json

import numpy as np
import pytest

from salesbot.config import ModelConfig
from salesbot.models import (
    METHOD_AGREEMENT,
    METHOD_CLASSIFIER,
    METHOD_SEMANTIC,
    ModelManager,
    ModelNotReady,
    responses_from_mapping,
)

from .conftest import RESPONSES, FakeModelManager, FakePredictor


def test_responses_follow_ids_not_dict_order():
    # Insertion order differs from ID order: list(keys())[i] would return the wrong reply
    mapping = {"second": 1, "first": 0, "third": 2}
    assert responses_from_mapping(mapping) == ["first", "second", "third"]


def test_responses_reject_gaps():
    with pytest.raises(ModelNotReady):
        responses_from_mapping({"a": 0, "b": 2})


def test_missing_artifacts_give_a_clear_error_without_paths(tmp_path):
    manager = ModelManager(ModelConfig(artifacts_dir=str(tmp_path / "secret-dir")))
    with pytest.raises(ModelNotReady, match="scripts/train.py") as info:
        manager.load()
    assert "no restart needed" in str(info.value)
    assert "secret-dir" not in str(info.value)
    assert not manager.is_loaded


def test_failed_load_is_retried_after_a_pause(config):
    manager = FakeModelManager(config, fail="not trained yet")
    with pytest.raises(ModelNotReady):
        manager.load()
    # Within the pause the remembered error is returned without touching the disk
    with pytest.raises(ModelNotReady):
        manager.load()
    assert manager.load_calls == 1
    # Training finishes: the next attempt after the pause succeeds, no restart needed
    manager.fail = ""
    manager.retry_seconds = 0
    manager.load()
    assert manager.is_loaded and manager.load_calls == 2 and manager.error is None


def test_size_mismatch_is_reported(tmp_path, monkeypatch):
    config = ModelConfig(artifacts_dir=str(tmp_path))
    for path in (config.model_path, config.semantic_model_path):
        (tmp_path / path.split("/")[-1]).mkdir()
    with open(config.label_mapping_path, "w") as f:
        json.dump({"a": 0, "b": 1}, f)
    np.save(config.embeddings_path, np.ones((3, 4), dtype=np.float32))

    class Head:
        class config:
            num_labels = 2

    monkeypatch.setattr(ModelManager, "_load_bert_model", lambda self: Head())
    monkeypatch.setattr(ModelManager, "_load_tokenizer", lambda self: object())
    monkeypatch.setattr(ModelManager, "_load_semantic_model", lambda self: object())
    with pytest.raises(ModelNotReady, match="3 embeddings"):
        ModelManager(config).load()


def test_models_load_once(config):
    manager = FakeModelManager(config)
    manager.load()
    manager.load()
    assert manager.load_calls == 1 and manager.is_loaded


def test_agreement_when_both_models_pick_the_same_reply(config):
    prediction = FakePredictor(FakeModelManager(config)).predict("Customer: I need a laptop")
    assert prediction.method == METHOD_AGREEMENT
    assert prediction.response == RESPONSES[0]
    assert prediction.similarity == pytest.approx(0.8)
    assert prediction.classifier_confidence == pytest.approx(0.7)


def test_classifier_pick_used_when_in_semantic_top_k(config):
    predictor = FakePredictor(FakeModelManager(config), probs=(0.1, 0.7, 0.1, 0.1), scores=(0.9, 0.5, 0.1, 0.0))
    prediction = predictor.predict("sleep")
    assert prediction.method == METHOD_CLASSIFIER
    assert prediction.response == RESPONSES[1]
    assert prediction.response_id == 1


def test_semantic_answer_when_classifier_disagrees(config):
    predictor = FakePredictor(FakeModelManager(config), probs=(0.1, 0.1, 0.1, 0.7), scores=(0.9, 0.5, 0.1, 0.0))
    prediction = predictor.predict("laptop")
    assert prediction.method == METHOD_SEMANTIC
    assert prediction.response == RESPONSES[0]
    assert prediction.response_id == 0


def test_query_is_cleaned_before_the_models_see_it(config):
    predictor = FakePredictor(FakeModelManager(config))
    predictor.get_response("Customer: Need a LAPTOP!!")
    assert predictor.queries == ["need a laptop"]


def test_semantic_search_returns_texts(config):
    results = FakePredictor(FakeModelManager(config)).semantic_search("laptop")
    assert [text for text, _ in results] == RESPONSES[:2]
