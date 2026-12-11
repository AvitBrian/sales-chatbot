from __future__ import annotations

from salesbot.preprocessing import TextPreprocessor


def test_strip_speaker_removes_dataset_labels():
    assert TextPreprocessor.strip_speaker("Customer: Hi there") == "Hi there"
    assert TextPreprocessor.strip_speaker("  salesman :Sure!") == "Sure!"
    assert TextPreprocessor.strip_speaker("No label here") == "No label here"


def test_clean_text_keeps_letters_only():
    assert TextPreprocessor.clean_text("Hello,   WORLD 123!") == "hello world"


def test_prepare_query_matches_training_and_serving():
    assert TextPreprocessor.prepare_query("Customer: I need a Laptop!") == "i need a laptop"
