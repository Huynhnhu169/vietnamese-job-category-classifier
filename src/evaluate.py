from __future__ import annotations
import argparse
import json
from src.utils import load_config, project_path

def evaluate(config: dict, model_type: str) -> dict:
    path = project_path("outputs/evaluation/classical_metrics.json" if model_type == "classical" else config["outputs"]["metrics_path"])
    if not path.exists(): raise FileNotFoundError(f"Metrics not found: {path}. Train the {model_type} model first.")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    print(f"{model_type.title()} accuracy={metrics['accuracy']:.4f}; macro_f1={metrics['macro_f1']:.4f}; weighted_f1={metrics['weighted_f1']:.4f}")
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-type", choices=["classical", "transformer"], default="classical")
    args = parser.parse_args(); evaluate(load_config(args.config), args.model_type)
