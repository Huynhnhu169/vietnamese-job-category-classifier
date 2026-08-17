from __future__ import annotations

import importlib.metadata
import json
import platform
from pathlib import Path

from src.utils import load_config, project_path

model = load_config("configs/model.yaml")["classification"]
packages = ["numpy", "pandas", "scikit-learn", "fastapi", "pydantic", "streamlit"]
report = {
    "python": platform.python_version(),
    "dependencies": {name: importlib.metadata.version(name) for name in packages},
    "random_seed": model["random_seed"],
    "dataset_sha256": model["dataset_sha256"],
    "split_manifest_sha256": model["split_manifest_sha256"],
    "artifacts": {key: {"path": value, "exists": project_path(value).exists()} for key, value in model.items() if key.endswith("_path")},
}
print(json.dumps(report, ensure_ascii=False, indent=2))
