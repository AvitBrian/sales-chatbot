from __future__ import annotations

import pytest

from salesbot.schema import validate_message


@pytest.mark.parametrize(
    "payload, error_part",
    [
        (None, "JSON object"),
        ([], "JSON object"),
        ({}, "Missing field"),
        ({"message": 3}, "must be a string"),
        ({"message": "   "}, "Type a message"),
        ({"message": "x" * 11}, "at most 10"),
        ({"message": "123 ???"}, "at least one word"),
    ],
)
def test_invalid_messages(payload, error_part):
    message, error = validate_message(payload, "message", max_chars=10)
    assert message is None
    assert error_part in error


def test_valid_message_is_trimmed():
    assert validate_message({"message": "  hi there "}, "message", max_chars=10) == ("hi there", None)
