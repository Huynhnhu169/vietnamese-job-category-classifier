from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.utils import ensure_parent, project_path

WHITESPACE_RE = re.compile(r"\s+")


def normalize_unicode(value: object) -> str:
    """Return stable NFC Unicode with normalized whitespace."""
    if pd.isna(value):
        return ""
    return WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", str(value))).strip()


def canonical_job_text(row: pd.Series, text_columns: list[str], text_weights: dict[str, int] | None = None) -> str:
    """Build the single canonical representation used for hashing and modeling."""
    weights = text_weights or {}
    parts: list[str] = []
    for column in text_columns:
        value = normalize_unicode(row.get(column, ""))
        if value:
            parts.extend([value] * max(1, int(weights.get(column, 1))))
    return normalize_unicode(" ".join(parts))


def stable_text_hash(text: object) -> str:
    canonical = normalize_unicode(text).casefold()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_and_resolve(frame: pd.DataFrame, report_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and all hashes carrying conflicting labels."""
    required = {"text_hash", "category"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing data-quality columns: {sorted(missing)}")
    label_counts = frame.groupby("text_hash")["category"].nunique()
    conflict_hashes = set(label_counts[label_counts > 1].index)
    conflicts = frame[frame["text_hash"].isin(conflict_hashes)].copy()
    report = {
        "input_rows": int(len(frame)),
        "unique_text_hashes": int(frame["text_hash"].nunique()),
        "rows_in_exact_duplicate_groups": int(frame.duplicated(["text_hash", "category"], keep=False).sum()),
        "exact_duplicate_rows_removed": int(frame.duplicated(["text_hash", "category"]).sum()),
        "conflicting_hashes": int(len(conflict_hashes)),
        "conflicting_rows_removed": int(len(conflicts)),
        "conflict_policy": "remove_all_examples_for_text_hashes_associated_with_multiple_labels",
    }
    clean = frame[~frame["text_hash"].isin(conflict_hashes)].drop_duplicates(["text_hash", "category"]).copy()
    report["output_rows"] = int(len(clean))
    directory = project_path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    conflicts.sort_values(["text_hash", "category"]).to_csv(directory / "label_conflicts.csv", index=False, encoding="utf-8-sig")
    (directory / "data_quality_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean.reset_index(drop=True), report


def assign_group_splits(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Assign deterministic stratified splits while keeping each hash in one split."""
    split_cfg = config["split"]
    test_size = float(split_cfg.get("test_size", 0.2))
    validation_size = float(split_cfg.get("validation_size", 0.1))
    if test_size <= 0 or validation_size < 0 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must sum to less than 1")
    seed = int(split_cfg["random_seed"])
    assignments: dict[str, str] = {}
    groups = frame[["text_hash", "category"]].drop_duplicates()
    if groups.groupby("text_hash")["category"].nunique().max() != 1:
        raise ValueError("Conflicting text hashes must be resolved before splitting.")
    for _, category_groups in groups.groupby("category", sort=True):
        hashes = category_groups["text_hash"].tolist()
        hashes.sort(key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())
        count = len(hashes)
        n_test = max(1, round(count * test_size)) if count >= 3 else 0
        n_validation = max(1, round(count * validation_size)) if validation_size and count - n_test >= 2 else 0
        for index, text_hash in enumerate(hashes):
            assignments[text_hash] = "test" if index < n_test else "validation" if index < n_test + n_validation else "train"
    result = frame.copy()
    result["split"] = result["text_hash"].map(assignments)
    if result.groupby("text_hash")["split"].nunique().max() != 1:
        raise AssertionError("A text hash was assigned to multiple splits.")
    return result


def write_split_manifest(frame: pd.DataFrame, path: str | Path) -> Path:
    target = ensure_parent(path)
    columns = [column for column in ["job_id", "text_hash", "category", "split"] if column in frame.columns]
    frame[columns].sort_values(["split", "text_hash"]).to_csv(target, index=False, encoding="utf-8-sig")
    return target
