from __future__ import annotations

import logging

from flask import Flask

__version__ = "1.0.0"


def create_app(config=None, predictor=None) -> Flask:
    """Loads the trained models unless a predictor is passed in; missing artifacts stop the start."""
    from .config import ModelConfig
    from .models import METHOD_LABELS, ModelManager, ResponsePredictor
    from .routes import bp

    config = config or ModelConfig.from_env()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.max_request_bytes
    app.json.sort_keys = False
    app.jinja_env.globals.update(version=__version__, method_labels=METHOD_LABELS)
    app.extensions["salesbot.config"] = config
    app.extensions["salesbot.predictor"] = predictor or ResponsePredictor(ModelManager(config))
    app.register_blueprint(bp)
    return app


def configure_logging(level: str | None = None) -> None:
    logging.basicConfig(level=level or "INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
