from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from salesbot.evaluation import (
    RULE_OPTIONS,
    choose_rule,
    compare_rules,
    mean_reciprocal_rank,
    tfidf_question_rankings,
    tfidf_response_rankings,
    token_f1,
    topk_hits,
)
from scripts import evaluate

from .conftest import RESPONSES, fake_predictor


def test_topk_hits_and_reciprocal_rank():
    assert topk_hits([[1, 2, 3], [4, 5, 6]], [2, 4], k=1) == 1
    assert topk_hits([[1, 2, 3], [4, 5, 6]], [2, 4], k=2) == 2
    assert mean_reciprocal_rank([[3, 1], [1, 3], [5, 6]], [1, 1, 1]) == pytest.approx((0.5 + 1 + 0) / 3, abs=1e-4)


def test_token_f1():
    assert token_f1("We have laptops", "we have laptops") == 1.0
    assert token_f1("abc", "xyz") == 0.0
    assert token_f1("we have laptops", "we have phones") == pytest.approx(2 / 3)


def test_tfidf_baselines():
    responses = ["we sell laptops for video editing", "sleep aids help you rest", "insurance plans"]
    assert tfidf_response_rankings(["laptop for video editing"], responses, k=2)[0][0] == 0
    rankings = tfidf_question_rankings(["need a laptop", "cannot sleep"], [0, 1], ["I cannot sleep at night"], k=2)
    assert rankings == [[1, 0]]


def test_compare_rules_scores_every_option():
    message = (np.array([0.9, 0.5, 0.6, 0.0]), np.array([0, 2, 1]), np.array([0.1, 0.9, 0.2]))
    results = compare_rules([message, message], [2, 2])
    by_label = {r["label"]: r for r in results}
    assert len(results) == len(RULE_OPTIONS)
    assert by_label["Matcher alone"]["top1"] == 0.0
    assert by_label["BERT re-ranks the shortlist"]["hits"] == 2
    assert choose_rule(results)["name"] in {"rerank", "blend"}


def test_choose_rule_prefers_bert_only_on_a_full_tie():
    tie = [
        {"rule": {"name": "matcher"}, "top1": 0.5, "mrr10": 0.6},
        {"rule": {"name": "rerank"}, "top1": 0.5, "mrr10": 0.6},
    ]
    assert choose_rule(tie)["name"] == "rerank"
    tie[0]["mrr10"] = 0.7
    assert choose_rule(tie)["name"] == "matcher"


def test_evaluate_scores_the_app_and_its_parts(config):
    train = pd.DataFrame({"question": ["a laptop", "sleep"], "answer": RESPONSES[:2]})
    test = pd.DataFrame({"question": ["the laptop", "rest"], "answer": [RESPONSES[0], RESPONSES[3]]})
    validation = [{"label": r, "top1": 0.5} for r in ["Matcher alone", "BERT re-ranks the shortlist"]]
    validation += [{"label": f"Blend, weight {w}", "top1": 0.1} for w in (0.1, 0.25, 0.5, 1.0)]
    metrics, rows = evaluate.evaluate(fake_predictor(config), train, test, k=2, validation=validation)
    assert metrics["app"]["top1"]["hits"] == 1 and metrics["matcher"]["top1"]["hits"] == 1
    assert metrics["rules"]["in_use"] == "BERT re-ranks the shortlist"
    assert metrics["rules"]["options"]["BERT re-ranks the shortlist"]["val_top1"] == 0.5
    assert metrics["shortlist_recall"]["hits"] == 1  # reply 3 is not on the shortlist of 3
    assert list(rows["exact_match"]) == [True, False]
