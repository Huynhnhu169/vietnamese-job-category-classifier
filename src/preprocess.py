from __future__ import annotations

import re
import unicodedata

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SYMBOL_RE = re.compile(r"[^\w\s#+.]", re.UNICODE)


def clean_text(value: object) -> str:
    """Light cleaning that preserves Vietnamese characters and useful tech tokens."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFC", str(value)).lower()
    text = URL_RE.sub(" ", text)
    text = SYMBOL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_transformer_text(value: object, use_word_segmentation: bool = False) -> str:
    """Conservative cleanup for transformer inputs; retains Vietnamese punctuation."""
    if pd.isna(value):
        return ""
    text = URL_RE.sub(" ", unicodedata.normalize("NFC", str(value)))
    text = re.sub(r"\s+", " ", text).strip()
    if use_word_segmentation and text:
        try:
            from underthesea import word_tokenize
            text = word_tokenize(text, format="text")
        except ImportError as error:
            raise ImportError("Install underthesea or set preprocessing.use_word_segmentation to false.") from error
    return text
