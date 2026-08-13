from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy
import pandas
import sklearn
import yaml

from src.utils import load_config, project_path, write_json


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_training_metadata(config: dict, source: str | Path) -> dict:
    source_path = project_path(source)
    config_bytes = yaml.safe_dump(config, sort_keys=True, allow_unicode=True).encode("utf-8")
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "library_versions": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "pyyaml": yaml.__version__,
        },
        "dataset_path": str(source_path),
        "dataset_sha256": _sha256_file(source_path),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "split_manifest": config["split"].get("manifest_path"),
        "random_seed": config["split"]["random_seed"],
    }
    write_json("outputs/models/best_classical_model.metadata.json", metadata)
    return metadata


if __name__ == "__main__":
    configuration = load_config()
    write_training_metadata(configuration, configuration["data"]["raw_path"])
