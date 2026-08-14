from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.utils import project_path

REQUIRED_SPLITS = {"train", "validation", "test"}
REQUIRED_MANIFEST_COLUMNS = {"job_id", "text_hash", "category", "split"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with project_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fingerprint(path: str | Path, expected: str, name: str) -> str:
    actual = sha256_file(path)
    if not expected:
        raise ValueError(f"Missing expected {name} SHA-256 fingerprint in config.")
    if actual.lower() != expected.lower():
        raise ValueError(f"{name} fingerprint mismatch: expected={expected}, actual={actual}")
    return actual


def load_fixed_split_manifest(path: str | Path, expected_sha256: str) -> pd.DataFrame:
    validate_fingerprint(path, expected_sha256, "split manifest")
    manifest = pd.read_csv(project_path(path), encoding="utf-8-sig", dtype={"text_hash": str})
    if missing := REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns):
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")
    if set(manifest["split"].unique()) != REQUIRED_SPLITS:
        raise ValueError(f"Manifest must contain exactly {sorted(REQUIRED_SPLITS)}")
    if manifest["text_hash"].duplicated().any():
        raise ValueError("Split manifest contains duplicate text_hash values.")
    if manifest.groupby("text_hash")["split"].nunique().max() != 1:
        raise AssertionError("A text hash occurs in more than one split.")
    return manifest


def attach_fixed_splits(jobs: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    if jobs["text_hash"].duplicated().any():
        raise ValueError("Clean job data must contain one row per text_hash.")
    job_hashes, manifest_hashes = set(jobs["text_hash"]), set(manifest["text_hash"])
    if job_hashes != manifest_hashes:
        raise ValueError(
            f"Dataset/manifest hash set mismatch: dataset_only={len(job_hashes-manifest_hashes)}, "
            f"manifest_only={len(manifest_hashes-job_hashes)}"
        )
    assigned = jobs.merge(manifest[["text_hash", "split", "category"]], on="text_hash", how="inner", suffixes=("", "_manifest"), validate="one_to_one")
    if not assigned["category"].equals(assigned["category_manifest"]):
        raise ValueError("Category mismatch between cleaned dataset and split manifest.")
    assigned = assigned.drop(columns="category_manifest")
    sets = {name: set(assigned.loc[assigned["split"] == name, "text_hash"]) for name in REQUIRED_SPLITS}
    if any(sets[left] & sets[right] for left in sets for right in sets if left < right):
        raise AssertionError("Hash overlap detected across fixed splits.")
    return assigned


def stratified_smoke_sample(frame: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    if per_class < 1:
        raise ValueError("smoke samples per class must be positive")
    pieces = []
    for (_, _), group in frame.groupby(["split", "category"], sort=True):
        pieces.append(group.sample(n=min(per_class, len(group)), random_state=seed))
    sampled = pd.concat(pieces, ignore_index=True)
    if set(sampled["split"]) != REQUIRED_SPLITS:
        raise ValueError("Smoke sample must retain train, validation, and test splits.")
    return sampled


def load_transformer_splits(jobs: pd.DataFrame, config: dict, smoke_test: bool = False) -> dict[str, pd.DataFrame]:
    split_cfg = config["split"]
    manifest = load_fixed_split_manifest(split_cfg["manifest_path"], split_cfg["manifest_sha256"])
    assigned = attach_fixed_splits(jobs, manifest)
    if smoke_test:
        smoke = config["smoke"]
        assigned = stratified_smoke_sample(assigned, int(smoke["samples_per_class_per_split"]), int(smoke.get("random_seed", split_cfg["random_seed"])))
    return {name: assigned[assigned["split"] == name].reset_index(drop=True) for name in ("train", "validation", "test")}
