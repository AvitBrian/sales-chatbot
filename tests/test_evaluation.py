from __future__ import annotations

import numpy as np
import pytest

from salesbot.charts import hit_rate_chart, token_f1_chart
from salesbot.evaluation import (
    agreement_sweep,
    combined_metrics,
    ranking_metrics,
    semantic_question_rankings,
    tfidf_question_rankings,
    tfidf_response_rankings,
    token_f1,
    topk_hits,
    wilson_interval,
)
from salesbot.models import Prediction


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


def _prediction(method, cls, sem):
    return Prediction(
        response="",
        method=method,
        similarity=0.5,
        classifier_confidence=0.5,
        classifier_top=[(cls, 0.5)],
        semantic_top=[(s, 0.5) for s in sem],
    )


def test_combined_metrics():
    responses = ["a", "b", "c"]
    preds = [_prediction("agreement", 0, [0, 1]), _prediction("semantic", 2, [1, 0])]
    result = combined_metrics(preds, [0, 0], responses, k=2)
    assert result["combined"]["top1"]["rate"] == 0.5
    assert result["agreement"]["classifier_pick_in_semantic_top2"]["rate"] == 0.5
    assert result["agreement"]["same_top1"]["hits"] == 1


def test_charts_render_svg():
    block = ranking_metrics([[0, 1], [1, 0]], [0, 0], ["a b", "c d"], k=2)
    metrics = {
        "top_k": 2,
        "classifier": block,
        "semantic": block,
        "combined": {"top1": block["top1"], "token_f1": 0.5},
        "baselines": {"tfidf_response": block, "tfidf_question": block},
    }
    for svg in (hit_rate_chart(metrics), token_f1_chart(metrics)):
        assert svg.startswith("<svg") and svg.endswith("</svg>")


def test_agreement_sweep_replays_the_rule():
    preds = [_prediction("classifier", 2, [1, 0, 2]), _prediction("agreement", 0, [0, 1, 2])]
    sweep = agreement_sweep(preds, [2, 0], [1, 3])
    assert sweep["1"]["hits"] == 1 and sweep["3"]["hits"] == 2


def test_semantic_question_rankings_use_the_encoder():
    vectors = {"need a laptop": [1, 0], "cannot sleep": [0, 1], "laptop please": [1, 0]}
    rankings = semantic_question_rankings(
        lambda texts: np.array([vectors[t] for t in texts], dtype=float),
        ["need a laptop", "cannot sleep"],
        [5, 7],
        ["laptop please"],
        k=2,
    )
    assert rankings == [[5, 7]]


def test_evaluate_script_reports_experiments(config):
    import importlib.util
    from pathlib import Path

    import pandas as pd

    from .conftest import RESPONSES, FakeModelManager, FakePredictor

    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("script_evaluate", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    manager = FakeModelManager(config)
    manager.semantic_model = type(
        "Encoder", (), {"encode": lambda self, texts, **_: np.eye(4)[[len(t) % 4 for t in texts]]}
    )()
    train = pd.DataFrame({"question": ["a laptop", "sleep"], "answer": RESPONSES[:2]})
    test = pd.DataFrame({"question": ["the laptop", "rest"], "answer": [RESPONSES[0], RESPONSES[3]]})
    metrics, rows = script.evaluate(FakePredictor(manager), train, test, k=2)
    assert set(metrics["experiments"]) == {"semantic_question", "combined_by_reply_seen", "agreement_k"}
    assert metrics["experiments"]["combined_by_reply_seen"]["seen"]["n"] == 1
    assert list(rows["exact_match"]) == [True, False]
