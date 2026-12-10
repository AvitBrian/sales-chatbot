"""Entry point for Gunicorn (`gunicorn wsgi:app`) and the Flask dev server (`python wsgi.py`)."""

from __future__ import annotations

import os

from salesbot import configure_logging, create_app

configure_logging(os.environ.get("SALESBOT_LOG_LEVEL"))
app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=os.environ.get("FLASK_DEBUG") == "1")
