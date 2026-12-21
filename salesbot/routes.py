from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, abort, current_app, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from . import __version__
from .evaluation import method_results
from .preprocessing import TextPreprocessor

bp = Blueprint("main", __name__)

ALTERNATIVES_SHOWN = 3


def _predictor():
    return current_app.extensions["salesbot.predictor"]


def _max_chars() -> int:
    return current_app.extensions["salesbot.config"].max_input_chars


def _read_message() -> str:
    """The customer message from the JSON body; a 400 carries a sentence the chat UI shows as is."""
    payload = request.get_json()
    if not isinstance(payload, dict) or not isinstance(payload.get("message"), str):
        abort(400, 'Send a JSON object with a "message" string, for example {"message": "Do you have laptops?"}.')
    message = payload["message"].strip()
    if not message:
        abort(400, "Type a message first.")
    if len(message) > _max_chars():
        abort(400, f"Messages can be at most {_max_chars()} characters (this one has {len(message)}).")
    if not TextPreprocessor.prepare_query(message):
        abort(400, "The message needs at least one word; the models only read letters.")
    return message


def _replies(top: list[tuple[int, float]]) -> list[dict]:
    responses = _predictor().model_manager.responses
    return [{"response": responses[i], "score": round(score, 4)} for i, score in top[:ALTERNATIVES_SHOWN]]


@bp.get("/")
def home():
    return render_template("chat.html", max_chars=_max_chars())


@bp.get("/performance")
def performance():
    path = Path(current_app.extensions["salesbot.config"].artifacts_dir) / "metrics.json"
    if not path.exists():
        return render_template("performance.html", metrics=None)
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return render_template("performance.html", metrics=metrics, methods=method_results(metrics))


@bp.get("/about")
def about():
    return render_template("about.html", max_chars=_max_chars())


@bp.post("/api/v1/predict")
def api_predict():
    """Answer one customer message: {"message": "..."} -> response, method and scores."""
    prediction = _predictor().predict(_read_message())
    return jsonify(
        {
            "response": prediction.response,
            "method": prediction.method,
            "similarity": round(prediction.similarity, 4),
            "rerank_score": round(prediction.rerank_score, 4),
            "alternatives": {
                "reranked": _replies(prediction.reranked),
                "semantic": _replies(prediction.semantic_top),
            },
        }
    )


@bp.get("/healthz")
def healthz():
    return jsonify({"status": "ok", "version": __version__, "responses": len(_predictor().model_manager.responses)})


@bp.app_errorhandler(HTTPException)
def http_error(error: HTTPException):
    """JSON for the API, which the chat shows as is; pages keep Flask's HTML error page."""
    if request.path.startswith("/api/"):
        return jsonify(error=error.description), error.code
    return error
