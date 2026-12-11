"""Text cleaning shared by training, evaluation and the web app, so the models see text prepared the same way."""

from __future__ import annotations

import re

SPEAKER_PREFIX = re.compile(r"^\s*(customer|salesman|salesperson)\s*:\s*", re.IGNORECASE)


class TextPreprocessor:
    @staticmethod
    def strip_speaker(text: str) -> str:
        """Remove a leading "Customer:" or "Salesman:" label from a dataset turn."""
        return SPEAKER_PREFIX.sub("", str(text)).strip()

    @staticmethod
    def clean_text(text: str) -> str:
        """Lowercase, keep only letters and spaces, and collapse runs of whitespace."""
        text = str(text).lower()
        text = re.sub(r"[^a-z\s]", "", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def prepare_query(cls, text: str) -> str:
        """The text as the classifier and the TF-IDF baselines read it: no speaker label, cleaned."""
        return cls.clean_text(cls.strip_speaker(text))
