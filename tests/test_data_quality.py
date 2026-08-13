import pandas as pd

from src.data_quality import assign_group_splits, audit_and_resolve, canonical_job_text, normalize_unicode, stable_text_hash


def test_vietnamese_unicode_round_trip_and_hash_equivalence():
    decomposed = "Việc làm AI"
    assert normalize_unicode(decomposed) == "Việc làm AI"
    assert stable_text_hash(decomposed) == stable_text_hash("Việc làm AI")


def test_canonical_text_is_deterministic():
    row = pd.Series({"title": " Kỹ sư AI ", "description": "Python\nSQL"})
    assert canonical_job_text(row, ["title", "description"], {"title": 2}) == "Kỹ sư AI Kỹ sư AI Python SQL"


def test_conflicts_and_duplicates_are_removed_and_reported(tmp_path):
    frame = pd.DataFrame({"job_id": [1, 2, 3, 4], "text_hash": ["same", "same", "conflict", "conflict"], "category": ["a", "a", "a", "b"], "text": ["x", "x", "y", "y"]})
    clean, report = audit_and_resolve(frame, tmp_path)
    assert len(clean) == 1
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["conflicting_hashes"] == 1
    assert report["conflicting_rows_removed"] == 2
    assert (tmp_path / "label_conflicts.csv").exists()


def test_group_split_is_deterministic_and_leakage_free():
    frame = pd.DataFrame([{"text_hash": f"{label}-{index}", "category": label, "text": f"text {index}"} for label in ("a", "b") for index in range(20)])
    config = {"split": {"test_size": 0.2, "validation_size": 0.1, "random_seed": 42}}
    first = assign_group_splits(frame, config)
    second = assign_group_splits(frame.sample(frac=1, random_state=7), config)
    assert first.set_index("text_hash")["split"].to_dict() == second.set_index("text_hash")["split"].to_dict()
    assert first.groupby("text_hash")["split"].nunique().max() == 1
    assert set(first["split"]) == {"train", "validation", "test"}
