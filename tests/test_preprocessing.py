from __future__ import annotations

from salesbot.preprocessing import TextPreprocessor


def test_strip_speaker_removes_dataset_labels():
    assert TextPreprocessor.strip_speaker("Customer: Hi there") == "Hi there"
    assert TextPreprocessor.strip_speaker("  salesman :Sure!") == "Sure!"
    assert TextPreprocessor.strip_speaker("No label here") == "No label here"


def test_prepare_query_keeps_lowercase_words_only():
    assert TextPreprocessor.prepare_query("Customer: I need a Laptop, 2 of them!") == "i need a laptop of them"
