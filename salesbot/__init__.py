"""Retrieval-based sales assistant: a fine-tuned classifier plus semantic search over salesperson replies."""

from __future__ import annotations

import logging

from flask import Flask

__version__ = "1.0.0"


def create_app(config=None, predictor=None) -> Flask:
    """Models load on the first request, not here. Tests pass a fake `predictor`."""
    from .config import ModelConfig
    from .models import ModelManager, ResponsePredictor
    from .routes import bp

    config = config or ModelConfig.from_env()
    if predictor is None:
        predictor = ResponsePredictor(ModelManager(config))

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.max_request_bytes  # reject large bodies before parsing them
    app.json.sort_keys = False
    app.extensions["salesbot.config"] = config
    app.extensions["salesbot.predictor"] = predictor
    app.register_blueprint(bp)
    return app


def configure_logging(level: str | None = None) -> None:
    """Log to stderr with timestamps; called by the entry points, never at import."""
    logging.basicConfig(level=level or "INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
