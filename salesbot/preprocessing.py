"""Text cleaning shared by training, evaluation and the web app, so the models see text prepared the same way."""

from __future__ import annotations

import re

SPEAKER_PREFIX = re.compile(r"^\s*(customer|salesman|salesperson)\s*:\s*", re.IGNORECASE)


class TextPreprocessor:
    @staticmethod
    def strip_speaker(text: str) -> str:
        return SPEAKER_PREFIX.sub("", text).strip()

    @staticmethod
    def clean_text(text: str) -> str:
        text = re.sub(r"[^a-z\s]", "", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def prepare_query(cls, text: str) -> str:
        """The text as the TF-IDF baselines read it: no speaker label, cleaned."""
        return cls.clean_text(cls.strip_speaker(text))
