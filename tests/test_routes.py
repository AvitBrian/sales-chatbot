from __future__ import annotations

from salesbot import create_app

from .conftest import RESPONSES, FakeModelManager, FakePredictor


def test_home_page(client):
    page = client.get("/")
    assert page.status_code == 200
    assert b"Talk to the sales assistant" in page.data
    assert b"chat.js" in page.data


def test_api_predict(client):
    res = client.post("/api/v1/predict", json={"message": "I need a laptop"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["response"] == RESPONSES[0]
    assert body["method"] == "agreement"
    assert 0 <= body["similarity"] <= 1
    assert body["rerank_score"] == 0.9
    assert [r["response"] for r in body["alternatives"]["reranked"]] == [RESPONSES[0], RESPONSES[2]]
    assert len(body["alternatives"]["semantic"]) == 2


def test_legacy_predict_route_still_works(client):
    res = client.post("/predict", json={"input": "I need a laptop"})
    assert res.status_code == 200
    assert res.get_json() == {"response": RESPONSES[0]}


def test_validation_errors_are_400(client):
    assert client.post("/api/v1/predict", json={"message": ""}).status_code == 400
    assert client.post("/api/v1/predict", json={"message": "x" * 201}).status_code == 400
    assert client.post("/predict", json={"message": "wrong field"}).status_code == 400


def test_non_json_body_is_415(client):
    res = client.post("/api/v1/predict", data="hello", content_type="text/plain")
    assert res.status_code == 415
    assert "JSON" in res.get_json()["error"]


def test_broken_json_is_400(client):
    res = client.post("/api/v1/predict", data="{not json", content_type="application/json")
    assert res.status_code == 400


def test_large_body_is_rejected_with_413(client):
    res = client.post("/api/v1/predict", json={"message": "a" * 20_000})
    assert res.status_code == 413
    assert "16 KB" in res.get_json()["error"]


def test_page_uses_configured_limits(client):
    page = client.get("/").data
    assert b'maxlength="200"' in page
    assert b'data-api="/api/v1/predict"' in page


def test_healthz_ok(client):
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"
    assert res.get_json()["responses"] == len(RESPONSES)


def test_missing_models_give_503_with_reason(config):
    predictor = FakePredictor(FakeModelManager(config, fail="trained artifacts are missing: classifier"))
    client = create_app(config=config, predictor=predictor).test_client()
    assert client.get("/").status_code == 200
    res = client.post("/api/v1/predict", json={"message": "hello"})
    assert res.status_code == 503
    assert "artifacts are missing" in res.get_json()["error"]
    assert client.get("/healthz").status_code == 503


def test_unexpected_errors_do_not_leak_details(config):
    class Broken(FakePredictor):
        def _rerank_scores(self, message, ids):
            raise RuntimeError("secret internal detail")

    client = create_app(config=config, predictor=Broken(FakeModelManager(config))).test_client()
    res = client.post("/api/v1/predict", json={"message": "hello"})
    assert res.status_code == 500
    assert "secret" not in res.get_json()["error"]


def test_server_picks_up_models_trained_after_start(config):
    manager = FakeModelManager(config, fail="the models are not trained yet")
    client = create_app(config=config, predictor=FakePredictor(manager)).test_client()
    assert client.get("/healthz").status_code == 503
    manager.fail, manager.retry_seconds = "", 0
    assert client.get("/healthz").status_code == 200
    assert client.post("/api/v1/predict", json={"message": "laptop"}).status_code == 200


def test_performance_page_without_results(client):
    page = client.get("/performance")
    assert page.status_code == 200
    assert b"No results yet" in page.data


def _metrics_file(config, training=None):
    import json
    from pathlib import Path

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
    }
    if training is not None:
        metrics["training"] = training
    Path(config.artifacts_dir).mkdir(parents=True)
    Path(config.artifacts_dir, "metrics.json").write_text(json.dumps(metrics))


def test_performance_page_shows_results(client, config):
    _metrics_file(config)
    page = client.get("/performance").data
    assert b"Results on 5 held-out customer messages" in page and b"<svg" in page
    assert b"the matcher shortlists 10" in page
    assert b"BERT re-ranks the shortlist (in use)" in page


def test_performance_page_shows_epochs(client, config):
    _metrics_file(config, training={"model_name": "tiny-bert", "epochs": 2})
    assert b"the re-ranker, tiny-bert trained for 2 epochs, orders them." in client.get("/performance").data


def test_performance_page_leaves_out_unknown_epochs(client, config):
    _metrics_file(config, training={"model_name": "tiny-bert"})
    page = client.get("/performance").data
    assert b"the re-ranker, tiny-bert, orders them." in page
    assert b"trained for" not in page


def test_performance_page_ignores_results_from_older_versions(client, config):
    import json
    from pathlib import Path

    Path(config.artifacts_dir).mkdir(parents=True)
    Path(config.artifacts_dir, "metrics.json").write_text(json.dumps({"top_k": 5, "combined": {}}))
    assert b"No results yet" in client.get("/performance").data


def test_about_page(client):
    assert b"Re-rank" in client.get("/about").data
