from __future__ import annotations

import json
from pathlib import Path

from salesbot import create_app

from .conftest import RESPONSES, fake_predictor


def test_api_predict(client):
    res = client.post("/api/v1/predict", json={"message": "I need a laptop"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["response"] == RESPONSES[0]
    assert body["method"] == "agreement"
    assert body["similarity"] == 0.8
    assert body["rerank_score"] == 0.9
    assert [r["response"] for r in body["alternatives"]["reranked"]] == [RESPONSES[0], RESPONSES[2]]
    assert len(body["alternatives"]["semantic"]) == 2


def test_invalid_messages_are_400_with_a_sentence_for_the_chat(client):
    for payload, error in [
        (["a list"], "JSON object"),
        ({"text": "wrong field"}, "JSON object"),
        ({"message": "   "}, "Type a message"),
        ({"message": "x" * 201}, "at most 200"),
        ({"message": "123 ???"}, "at least one word"),
    ]:
        res = client.post("/api/v1/predict", json=payload)
        assert res.status_code == 400
        assert error in res.get_json()["error"]


def test_bad_requests_get_json_errors(client):
    assert client.post("/api/v1/predict", data="hello", content_type="text/plain").status_code == 415
    assert client.post("/api/v1/predict", data="{not json", content_type="application/json").status_code == 400
    res = client.post("/api/v1/predict", json={"message": "a" * 20_000})
    assert res.status_code == 413
    assert res.get_json()["error"]


def test_unexpected_errors_are_500_without_details(config):
    predictor = fake_predictor(config)
    predictor.model_manager.reranker.predict = lambda *args, **kwargs: 1 / 0
    client = create_app(config=config, predictor=predictor).test_client()
    res = client.post("/api/v1/predict", json={"message": "hello"})
    assert res.status_code == 500
    assert "division" not in res.get_json()["error"]


def test_page_errors_stay_html(client):
    res = client.get("/no-such-page")
    assert res.status_code == 404 and res.mimetype == "text/html"


def test_healthz(client):
    assert client.get("/healthz").get_json()["responses"] == len(RESPONSES)


def test_pages_render(client):
    assert b"Talk to the sales assistant" in client.get("/").data
    assert b"Re-rank" in client.get("/about").data
    assert b"No results yet" in client.get("/performance").data


def test_performance_page_shows_results(client, config):
    rate = {"rate": 0.4, "hits": 2, "n": 5, "ci95": [0.1, 0.8]}
    block = {"top1": rate, "top2": rate, "token_f1": 0.5}
    metrics = {
        "top_k": 2,
        "test_messages": 5,
        "responses_in_bank": 4,
        "depth": 10,
        "app": {**block, "answered_by": {"agreement": rate, "reranked": rate}},
        "matcher": block,
        "shortlist_recall": rate,
        "rules": {
            "in_use": "BERT re-ranks the shortlist",
            "options": {
                "Matcher alone": {"val_top1": 0.3, "test_top1": rate},
                "BERT re-ranks the shortlist": {"val_top1": 0.4, "test_top1": rate},
            },
        },
        "baselines": {"tfidf_response": block, "tfidf_question": block},
        "training": {"model_name": "tiny-bert", "epochs": 2},
    }
    Path(config.artifacts_dir).mkdir(parents=True)
    Path(config.artifacts_dir, "metrics.json").write_text(json.dumps(metrics))
    page = client.get("/performance").data
    assert b"Results on 5 held-out customer messages" in page
    assert b"the re-ranker, tiny-bert trained for 2 epochs, orders them." in page
    assert b"BERT re-ranks the shortlist (in use)" in page
