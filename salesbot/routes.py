"""Chat, performance and about pages, JSON API and health check."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from flask import Blueprint, current_app, jsonify, render_template, request

from . import __version__
from .charts import agreement_k_chart, hit_rate_chart, token_f1_chart
from .models import ModelNotReady
from .schema import validate_message

logger = logging.getLogger(__name__)

bp = Blueprint("main", __name__)

ALTERNATIVES_SHOWN = 3  # candidates per method in the API response and the chat's "Why this reply"


def _predictor():
    return current_app.extensions["salesbot.predictor"]


def _max_chars() -> int:
    return current_app.extensions["salesbot.config"].max_input_chars


def _capitalize_first(text: str) -> str:
    """Error messages start in lowercase; capitalise only the first letter (str.capitalize lowercases the rest)."""
    return text[:1].upper() + text[1:]


def _read_message(field: str):
    """Validate the JSON body; returns (message, None) or (None, error response)."""
    if not request.is_json:
        return None, (jsonify({"error": "Send the message as JSON with Content-Type: application/json."}), 415)
    message, error = validate_message(request.get_json(silent=True), field, _max_chars())
    if error:
        return None, (jsonify({"error": error}), 400)
    return message, None


def _answer(message: str):
    """Run the predictor and turn failures into JSON errors (never a stack trace)."""
    try:
        return _predictor().predict(message), None
    except ModelNotReady as exc:
        return None, (jsonify({"error": _capitalize_first(str(exc))}), 503)
    except Exception:
        logger.exception("Prediction failed")
        return None, (jsonify({"error": "Something went wrong while answering. Check the server log."}), 500)


def _ranked(top: list[tuple[int, float]]) -> list[dict]:
    """The first candidates of one method as reply text and rounded score."""
    responses = _predictor().model_manager.responses
    return [{"response": responses[i], "score": round(score, 4)} for i, score in top[:ALTERNATIVES_SHOWN]]


def _metrics() -> dict | None:
    """The results written by scripts/evaluate.py, or None before the first evaluation."""
    path = Path(current_app.extensions["salesbot.config"].artifacts_dir) / "metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@bp.get("/")
def home():
    return render_template("chat.html", version=__version__, max_chars=_max_chars())


@bp.get("/performance")
def performance():
    metrics = _metrics()
    charts = {}
    if metrics:
        charts = {"hit_rate": hit_rate_chart(metrics), "token_f1": token_f1_chart(metrics)}
        if "experiments" in metrics:
            charts["agreement_k"] = agreement_k_chart(metrics)
    return render_template("performance.html", metrics=metrics, charts=charts, version=__version__)


@bp.get("/about")
def about():
    return render_template("about.html", version=__version__, top_k=current_app.extensions["salesbot.config"].top_k)


@bp.app_errorhandler(413)
def too_large(_error):
    limit = current_app.config["MAX_CONTENT_LENGTH"] // 1024
    return jsonify({"error": f"The request is larger than {limit} KB."}), 413


@bp.post("/api/v1/predict")
def api_predict():
    """Answer one customer message: {"message": "..."} -> response, method and scores."""
    message, failure = _read_message("message")
    if failure:
        return failure
    prediction, failure = _answer(message)
    if failure:
        return failure
    return jsonify(
        {
            "response": prediction.response,
            "method": prediction.method,
            "similarity": round(prediction.similarity, 4),
            "classifier_confidence": round(prediction.classifier_confidence, 4),
            "alternatives": {
                "classifier": _ranked(prediction.classifier_top),
                "semantic": _ranked(prediction.semantic_top),
            },
        }
    )


@bp.post("/predict")
def predict():
    """Older endpoint kept for existing clients: {"input": "..."} -> {"response": "..."}."""
    message, failure = _read_message("input")
    if failure:
        return failure
    prediction, failure = _answer(message)
    if failure:
        return failure
    return jsonify({"response": prediction.response})


@bp.get("/healthz")
def healthz():
    """200 when the models are loaded (loading them on first call), 503 otherwise."""
    manager = _predictor().model_manager
    try:
        manager.load()
    except ModelNotReady as exc:
        error = _capitalize_first(str(exc))
        return jsonify({"status": "unavailable", "version": __version__, "error": error}), 503
    return jsonify({"status": "ok", "version": __version__, "responses": len(manager.responses)})
