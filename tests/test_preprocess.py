from src.preprocess import clean_text, clean_transformer_text


def test_clean_text_preserves_vietnamese_and_tech_tokens():
    assert clean_text("Tuyển Kỹ sư C++ / AI!") == "tuyển kỹ sư c++ ai"


def test_transformer_cleaning_preserves_punctuation():
    assert clean_transformer_text("Việc làm AI, tại Hà Nội.") == "Việc làm AI, tại Hà Nội."


def test_missing_value_is_empty():
    assert clean_text(None) == ""
