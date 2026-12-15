from __future__ import annotations

import numpy as np
import pytest

from salesbot.charts import hit_rate_chart, rule_chart, token_f1_chart
from salesbot.evaluation import (
    RULE_OPTIONS,
    choose_rule,
    compare_rules,
    mean_reciprocal_rank,
    ranking_metrics,
    rule_label,
    tfidf_question_rankings,
    tfidf_response_rankings,
    token_f1,
    topk_hits,
    wilson_interval,
)


def test_topk_hits():
    assert topk_hits([[1, 2, 3], [4, 5, 6]], [2, 4], k=1) == 1
    assert topk_hits([[1, 2, 3], [4, 5, 6]], [2, 4], k=2) == 2


def test_token_f1():
    assert token_f1("We have laptops", "we have laptops") == 1.0
    assert token_f1("abc", "xyz") == 0.0
    assert token_f1("we have laptops", "we have phones") == pytest.approx(2 / 3)


def test_wilson_interval_contains_rate():
    lo, hi = wilson_interval(5, 20)
    assert lo < 0.25 < hi
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_tfidf_baselines():
    responses = ["we sell laptops for video editing", "sleep aids help you rest", "insurance plans"]
    assert tfidf_response_rankings(["laptop for video editing"], responses, k=2)[0][0] == 0
    rankings = tfidf_question_rankings(["need a laptop", "cannot sleep"], [0, 1], ["I cannot sleep at night"], k=2)
    assert rankings == [[1, 0]]


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([[3, 1], [1, 3], [5, 6]], [1, 1, 1]) == pytest.approx((0.5 + 1 + 0) / 3, abs=1e-4)


def test_compare_rules_scores_every_option():
    message = (np.array([0.9, 0.5, 0.6, 0.0]), np.array([0, 2, 1]), np.array([0.1, 0.9, 0.2]))
    results = compare_rules([message, message], [2, 2])
    by_label = {r["label"]: r for r in results}
    assert len(results) == len(RULE_OPTIONS)
    assert by_label["Matcher alone"]["top1"] == 0.0
    assert by_label["BERT re-ranks the shortlist"]["top1"] == 1.0
    assert choose_rule(results)["name"] in {"rerank", "blend"}


def test_choose_rule_prefers_bert_only_on_a_full_tie():
    tie = [
        {"rule": {"name": "matcher"}, "top1": 0.5, "mrr10": 0.6},
        {"rule": {"name": "rerank"}, "top1": 0.5, "mrr10": 0.6},
    ]
    assert choose_rule(tie)["name"] == "rerank"
    tie[0]["mrr10"] = 0.7
    assert choose_rule(tie)["name"] == "matcher"


def test_rule_labels():
    assert [rule_label(r) for r in RULE_OPTIONS[:3]] == [
        "Matcher alone",
        "BERT re-ranks the shortlist",
        "Blend, weight 0.1",
    ]


def _metrics_for_charts():
    block = ranking_metrics([[0, 1], [1, 0]], [0, 0], ["a b", "c d"], k=2)
    rate = block["top1"]
    return {
        "top_k": 2,
        "app": block,
        "matcher": block,
        "baselines": {"tfidf_response": block, "tfidf_question": block},
        "rules": {
            "in_use": "Matcher alone",
            "options": {"Matcher alone": {"test_top1": rate}, "BERT re-ranks the shortlist": {"test_top1": rate}},
        },
    }


def test_charts_render_svg():
    metrics = _metrics_for_charts()
    for svg in (hit_rate_chart(metrics), token_f1_chart(metrics), rule_chart(metrics)):
        assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "Matcher alone (in use)" in rule_chart(metrics)


def test_evaluate_script_scores_the_app_and_its_parts(config):
    import importlib.util
    from pathlib import Path

    import pandas as pd

    from .conftest import RESPONSES, FakeModelManager, FakePredictor

    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("script_evaluate", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    train = pd.DataFrame({"question": ["a laptop", "sleep"], "answer": RESPONSES[:2]})
    test = pd.DataFrame({"question": ["the laptop", "rest"], "answer": [RESPONSES[0], RESPONSES[3]]})
    validation = [{"label": "BERT re-ranks the shortlist", "top1": 0.5}]
    metrics, rows = script.evaluate(FakePredictor(FakeModelManager(config)), train, test, k=2, validation=validation)
    assert metrics["app"]["top1"]["hits"] == 1 and metrics["matcher"]["top1"]["hits"] == 1
    assert metrics["rules"]["in_use"] == "BERT re-ranks the shortlist"
    assert metrics["rules"]["options"]["BERT re-ranks the shortlist"]["val_top1"] == 0.5
    assert metrics["shortlist_recall"]["hits"] == 1  # reply 3 is not on the shortlist of 3
    assert list(rows["exact_match"]) == [True, False]
