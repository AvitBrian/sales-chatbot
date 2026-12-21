from __future__ import annotations

import numpy as np
import pytest

from salesbot.models import METHOD_AGREEMENT, METHOD_RERANKED, METHOD_SEMANTIC, combine_scores

from .conftest import RESPONSES, fake_predictor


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


def test_bert_keeping_the_closest_reply_is_agreement(config):
    prediction = fake_predictor(config).predict("I need a laptop")
    assert prediction.method == METHOD_AGREEMENT
    assert prediction.response == RESPONSES[0]
    assert prediction.similarity == pytest.approx(0.8)
    assert prediction.rerank_score == pytest.approx(0.9)
    assert [i for i, _ in prediction.reranked] == [0, 2]


def test_bert_moves_another_reply_from_the_shortlist_first(config):
    prediction = fake_predictor(config, rerank=(0.1, 0.2, 0.9, 1.0)).predict("sleep")
    assert prediction.method == METHOD_RERANKED
    assert prediction.response == RESPONSES[2]  # reply 3 scores higher but is not on the shortlist of 3
    assert prediction.semantic_top[0][0] == 0


def test_matcher_alone_when_validation_chose_it(config):
    prediction = fake_predictor(config, rule={"name": "matcher"}, rerank=(0.1, 0.2, 0.9, 1.0)).predict("laptop")
    assert prediction.method == METHOD_SEMANTIC
    assert prediction.response == RESPONSES[0]


def test_speaker_label_is_removed_before_the_models_see_it(config):
    predictor = fake_predictor(config)
    predictor.predict("Customer: Need a LAPTOP!!")
    assert predictor.model_manager.semantic_model.messages == ["Need a LAPTOP!!"]
