"""Validation of incoming chat messages, shared by the JSON API and the legacy route."""

from __future__ import annotations

from typing import Any

from .preprocessing import TextPreprocessor


def validate_message(payload: Any, field: str, max_chars: int) -> tuple[str | None, str | None]:
    """Returns (message, None), or (None, error) with a sentence the chat UI can show as is."""
    if not isinstance(payload, dict):
        return None, 'Send a JSON object, for example {"' + field + '": "Do you have laptops for video editing?"}.'
    value = payload.get(field)
    if value is None:
        return None, f"Missing field '{field}'."
    if not isinstance(value, str):
        return None, f"Field '{field}' must be a string."
    message = value.strip()
    if not message:
        return None, "Type a message first."
    if len(message) > max_chars:
        return None, f"Messages can be at most {max_chars} characters (this one has {len(message)})."
    if not TextPreprocessor.prepare_query(message):
        return None, "The message needs at least one word; the models only read letters."
    return message, None
