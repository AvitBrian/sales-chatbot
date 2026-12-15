from __future__ import annotations

import json

import numpy as np
import pytest

from salesbot.config import ModelConfig
from salesbot.models import (
    METHOD_AGREEMENT,
    METHOD_RERANKED,
    METHOD_SEMANTIC,
    ModelManager,
    ModelNotReady,
    combine_scores,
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
    manager.fail = ""
    manager.retry_seconds = 0
    manager.load()
    assert manager.is_loaded and manager.load_calls == 2 and manager.error is None


def test_size_mismatch_is_reported(tmp_path, monkeypatch):
    config = ModelConfig(artifacts_dir=str(tmp_path))
    for path in (config.reranker_path, config.semantic_model_path):
        (tmp_path / path.split("/")[-1]).mkdir()
    with open(config.label_mapping_path, "w") as f:
        json.dump({"a": 0, "b": 1}, f)
    with open(config.settings_path, "w") as f:
        json.dump({"rule": {"name": "matcher"}, "depth": 2}, f)
    np.save(config.embeddings_path, np.ones((3, 4), dtype=np.float32))
    monkeypatch.setattr(ModelManager, "_load_reranker", lambda self: object())
    monkeypatch.setattr(ModelManager, "_load_semantic_model", lambda self: object())
    with pytest.raises(ModelNotReady, match="3 embeddings"):
        ModelManager(config).load()


def test_models_load_once(config):
    manager = FakeModelManager(config)
    manager.load()
    manager.load()
    assert manager.load_calls == 1 and manager.is_loaded


def test_rerank_orders_the_shortlist_by_bert():
    similarity = np.array([0.9, 0.5, 0.1, 0.4])
    combined = combine_scores(similarity, np.array([0, 1, 3]), np.array([0.2, 0.3, 0.9]), {"name": "rerank"})
    assert list(np.argsort(-combined)) == [3, 1, 0, 2]  # reply 2 is off the shortlist, so it comes last


def test_blend_lets_bert_move_close_calls_only():
    similarity = np.array([0.6, 0.5, 0.1, 0.0])
    shortlist, bert = np.array([0, 1]), np.array([0.1, 0.9])
    light = combine_scores(similarity, shortlist, bert, {"name": "blend", "value": 0.1})
    strong = combine_scores(similarity, shortlist, bert, {"name": "blend", "value": 1.0})
    assert np.argmax(light) == 0 and np.argmax(strong) == 1


def test_matcher_rule_ignores_bert():
    similarity = np.array([0.6, 0.5])
    combined = combine_scores(similarity, np.array([0, 1]), np.array([0.0, 1.0]), {"name": "matcher"})
    assert list(combined) == list(similarity)


def test_bert_keeping_the_closest_reply_is_agreement(config):
    prediction = FakePredictor(FakeModelManager(config)).predict("Customer: I need a laptop")
    assert prediction.method == METHOD_AGREEMENT
    assert prediction.response == RESPONSES[0]
    assert prediction.similarity == pytest.approx(0.8)
    assert prediction.rerank_score == pytest.approx(0.9)
    assert [i for i, _ in prediction.reranked] == [0, 2]


def test_bert_moves_another_reply_from_the_shortlist_first(config):
    predictor = FakePredictor(FakeModelManager(config), rerank=(0.1, 0.2, 0.9, 1.0))
    prediction = predictor.predict("sleep")
    assert prediction.method == METHOD_RERANKED
    assert prediction.response == RESPONSES[2]  # reply 3 scores higher but is not on the shortlist of 3
    assert prediction.semantic_top[0][0] == 0


def test_matcher_alone_when_validation_chose_it(config):
    manager = FakeModelManager(config, rule={"name": "matcher"})
    prediction = FakePredictor(manager, rerank=(0.1, 0.2, 0.9, 1.0)).predict("laptop")
    assert prediction.method == METHOD_SEMANTIC
    assert prediction.response == RESPONSES[0]


def test_speaker_label_is_removed_before_the_models_see_it(config):
    predictor = FakePredictor(FakeModelManager(config))
    predictor.get_response("Customer: Need a LAPTOP!!")
    assert predictor.queries == ["Need a LAPTOP!!"]


def test_semantic_search_returns_texts(config):
    results = FakePredictor(FakeModelManager(config)).semantic_search("laptop")
    assert [text for text, _ in results] == RESPONSES[:2]
