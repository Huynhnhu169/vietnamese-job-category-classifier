from pathlib import Path

import pandas as pd
import pytest

from src.train_transformer import parse_args, resolve_checkpoint, resolve_model_config, resolve_output_dir
from src.transformer_data import attach_fixed_splits, load_fixed_split_manifest, sha256_file, stratified_smoke_sample
from src.data_quality import canonical_job_text, stable_text_hash


def _manifest(tmp_path: Path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame([
        {"job_id": 1, "text_hash": "a", "category": "x", "split": "train"},
        {"job_id": 2, "text_hash": "b", "category": "x", "split": "validation"},
        {"job_id": 3, "text_hash": "c", "category": "x", "split": "test"},
    ]).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_fixed_manifest_loads_only_with_matching_fingerprint(tmp_path):
    path = _manifest(tmp_path)
    loaded = load_fixed_split_manifest(path, sha256_file(path))
    assert set(loaded["split"]) == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_fixed_split_manifest(path, "0" * 64)


def test_attach_split_rejects_dataset_manifest_mismatch(tmp_path):
    manifest = load_fixed_split_manifest(_manifest(tmp_path), sha256_file(_manifest(tmp_path)))
    jobs = pd.DataFrame([{"job_id": 1, "text_hash": "a", "category": "x"}])
    with pytest.raises(ValueError, match="hash set mismatch"):
        attach_fixed_splits(jobs, manifest)


def test_smoke_sampling_is_stratified_by_split_and_class():
    frame = pd.DataFrame([
        {"split": split, "category": category, "text_hash": f"{split}-{category}-{index}"}
        for split in ("train", "validation", "test") for category in ("a", "b") for index in range(4)
    ])
    sampled = stratified_smoke_sample(frame, per_class=2, seed=42)
    assert sampled.groupby(["split", "category"]).size().eq(2).all()
    assert sampled["text_hash"].nunique() == len(sampled)


def test_resume_and_smoke_cli_parsing():
    args = parse_args(["--config", "x.yaml", "--resume-from-checkpoint", "checkpoint-10", "--output-dir", "out", "--smoke-test"])
    assert args.resume_from_checkpoint == "checkpoint-10"
    assert args.output_dir == "out"
    assert args.smoke_test is True
    assert parse_args(["--resume-from-checkpoint"]).resume_from_checkpoint is True


def test_resolve_latest_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    assert resolve_checkpoint(True, tmp_path).endswith("checkpoint-10")


def test_smoke_output_cannot_overwrite_official(tmp_path):
    config = {"outputs": {"official_root": str(tmp_path / "official"), "smoke_root": str(tmp_path / "smoke")}}
    assert resolve_output_dir(config, None, True) == tmp_path / "smoke"
    with pytest.raises(ValueError, match="must not"):
        resolve_output_dir(config, str(tmp_path / "official"), True)


def test_transformer_model_text_does_not_change_phase1_hash_basis():
    row = pd.Series({"title": "AI", "description": "Python"})
    phase1_canonical = canonical_job_text(row, ["title", "description"], {"title": 3})
    transformer_text = canonical_job_text(row, ["title", "description"], {})
    assert phase1_canonical != transformer_text
    assert stable_text_hash(phase1_canonical) == stable_text_hash("AI AI AI Python")


def test_smoke_only_allows_mismatched_classifier_head():
    source = Path("src/train_transformer.py").read_text(encoding="utf-8")
    assert "ignore_mismatched_sizes=bool(smoke_test)" in source


def test_smoke_metadata_uses_effective_model_override():
    config = {
        "model": {"model_name": "vinai/phobert-base", "max_length": 256},
        "smoke": {"model_overrides": {"model_name": "tiny-random-roberta", "max_length": 64}},
    }
    assert resolve_model_config(config, True)["model_name"] == "tiny-random-roberta"
    assert resolve_model_config(config, True)["max_length"] == 64
    assert resolve_model_config(config, False)["model_name"] == "vinai/phobert-base"
