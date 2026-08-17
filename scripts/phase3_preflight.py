from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.load_data import load_jobs
from src.train_transformer import load_transformer_config
from src.transformer_data import load_transformer_splits, validate_fingerprint
from src.utils import console_json


def run_preflight(config_path: str) -> dict:
    config = load_transformer_config(config_path)
    dataset_sha = validate_fingerprint(config["data"]["raw_path"], config["data"]["dataset_sha256"], "dataset")
    jobs, using_sample, source = load_jobs(config, transformer_text=True)
    if using_sample:
        raise ValueError("Phase 3 preflight requires the full VietJobs dataset.")
    splits = load_transformer_splits(jobs, config)
    hashes = {name: set(frame["text_hash"]) for name, frame in splits.items()}
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    overlap = {f"{left}_{right}": len(hashes[left] & hashes[right]) for left, right in pairs}
    if any(overlap.values()):
        raise AssertionError(f"Hash overlap detected: {overlap}")
    return {
        "status": "ready", "dataset_source": str(source), "dataset_sha256": dataset_sha,
        "split_manifest_sha256": config["split"]["manifest_sha256"],
        "split_counts": {name: len(frame) for name, frame in splits.items()},
        "category_counts": {name: int(frame["category"].nunique()) for name, frame in splits.items()},
        "hash_overlap": overlap, "official_model": config["model"]["model_name"],
        "note": "No model was downloaded or trained by preflight.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate Phase 3 inputs without downloading or training a model.")
    parser.add_argument("--config", default="configs/transformer.yaml")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = run_preflight(args.config)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    console_json(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
