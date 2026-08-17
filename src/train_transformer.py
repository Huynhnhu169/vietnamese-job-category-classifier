from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from src.load_data import load_jobs
from src.transformer_data import load_transformer_splits, validate_fingerprint
from src.utils import ensure_parent, load_config, project_path, write_json


def _metrics(eval_pred):
    logits, labels = eval_pred
    predicted = np.argmax(logits, axis=-1)
    return {"accuracy": float(accuracy_score(labels, predicted)), "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, predicted, average="weighted", zero_division=0))}


class TokenizedTextDataset:
    def __init__(self, texts: pd.Series, labels: pd.Series, tokenizer, max_length: int):
        self.encodings = tokenizer(texts.tolist(), truncation=True, max_length=max_length)
        self.labels = labels.astype(int).tolist()

    def __len__(self): return len(self.labels)

    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train PhoBERT on the Phase 1 fixed split manifest.")
    parser.add_argument("--config", default="configs/transformer.yaml")
    parser.add_argument("--resume-from-checkpoint", nargs="?", const=True, default=None)
    parser.add_argument("--output-dir")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args(argv)


def load_transformer_config(path: str) -> dict:
    config = load_config(path)
    parent = config.pop("extends", None)
    if parent:
        base = load_config(parent)
        base.update(config)
        return base
    return config


def resolve_output_dir(config: dict, cli_output_dir: str | None, smoke_test: bool) -> Path:
    configured = config["outputs"]["smoke_root" if smoke_test else "official_root"]
    target = project_path(cli_output_dir or configured)
    official = project_path(config["outputs"]["official_root"])
    if smoke_test and (target == official or official in target.parents):
        raise ValueError("Smoke output directory must not be the official output directory.")
    return target


def resolve_model_config(config: dict, smoke_test: bool) -> dict:
    overrides = config.get("smoke", {}).get("model_overrides", {}) if smoke_test else {}
    return {**config["model"], **overrides}


def resolve_checkpoint(value, output_dir: Path):
    if value is None: return None
    if value is True:
        checkpoints = sorted((output_dir / "checkpoints").glob("checkpoint-*"), key=lambda path: path.stat().st_mtime)
        if not checkpoints: raise FileNotFoundError("No checkpoint found to resume.")
        return str(checkpoints[-1])
    path = project_path(value)
    if not path.exists(): raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    return str(path)


def _git_commit():
    try: return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception: return None


def _versions():
    names = ["torch", "transformers", "accelerate", "pandas", "scikit-learn", "numpy"]
    return {name: version(name) for name in names}


def prepare_run(config: dict, output_dir: Path, smoke_test: bool, resume_checkpoint) -> tuple[dict, dict]:
    validate_fingerprint(config["data"]["raw_path"], config["data"]["dataset_sha256"], "dataset")
    jobs, using_sample, _ = load_jobs(config, transformer_text=True)
    if using_sample: raise ValueError("Transformer runs require the full verified VietJobs dataset.")
    splits = load_transformer_splits(jobs, config, smoke_test)
    config_sha = hashlib.sha256(yaml.safe_dump(config, sort_keys=True, allow_unicode=True).encode()).hexdigest()
    model_cfg = resolve_model_config(config, smoke_test)
    now = datetime.now(timezone.utc)
    metadata = {
        "run_id": f"{'smoke' if smoke_test else 'official'}-{now.strftime('%Y%m%dT%H%M%SZ')}",
        "run_type": "smoke" if smoke_test else "official", "status": "started",
        "model_name": model_cfg["model_name"], "dataset_sha256": config["data"]["dataset_sha256"],
        "split_manifest_sha256": config["split"]["manifest_sha256"], "config_sha256": config_sha,
        "split_counts": {name: len(frame) for name, frame in splits.items()},
        "resume_from_checkpoint": resume_checkpoint, "git_commit": _git_commit(),
        "python_version": platform.python_version(), "library_versions": _versions(),
        "started_at_utc": now.isoformat(), "completed_at_utc": None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_metadata.json", metadata)
    (output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy2(project_path(config["split"]["manifest_path"]), output_dir / "split_manifest.csv")
    return splits, metadata


def train_transformer(config: dict, output_dir: Path, smoke_test=False, resume_from_checkpoint=None):
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments

    checkpoint = resolve_checkpoint(resume_from_checkpoint, output_dir)
    splits, metadata = prepare_run(config, output_dir, smoke_test, checkpoint)
    encoder = LabelEncoder().fit(pd.concat([frame["category"] for frame in splits.values()]))
    for frame in splits.values(): frame["label"] = encoder.transform(frame["category"])
    write_json(output_dir / "label_mapping.json", {str(i): label for i, label in enumerate(encoder.classes_)})
    model_cfg = resolve_model_config(config, smoke_test)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"])
    datasets = {name: TokenizedTextDataset(frame["text"], frame["label"], tokenizer, int(model_cfg["max_length"])) for name, frame in splits.items()}
    id2label = {i: label for i, label in enumerate(encoder.classes_)}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg["model_name"],
        num_labels=len(id2label),
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
        # The tiny smoke checkpoint ships with a 2-label head. Replace only that
        # smoke head with a fresh 16-label layer; keep official loading strict.
        ignore_mismatched_sizes=bool(smoke_test),
    )
    checkpoint_dir = output_dir / "checkpoints"
    kwargs = dict(output_dir=str(checkpoint_dir), num_train_epochs=float(model_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(model_cfg["train_batch_size"]), per_device_eval_batch_size=int(model_cfg["eval_batch_size"]),
        learning_rate=float(model_cfg["learning_rate"]), weight_decay=float(model_cfg["weight_decay"]),
        fp16=bool(model_cfg["fp16"] and torch.cuda.is_available()), save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True, report_to="none", logging_steps=10,
        seed=int(config["split"]["random_seed"]), data_seed=int(config["split"]["random_seed"]))
    kwargs["eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"] = "epoch"
    args = TrainingArguments(**kwargs)
    trainer_kwargs = dict(model=model, args=args, train_dataset=datasets["train"], eval_dataset=datasets["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer), compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=int(model_cfg["early_stopping_patience"]))])
    trainer_kwargs["processing_class" if "processing_class" in inspect.signature(Trainer).parameters else "tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
        model_dir = output_dir / "model"
        trainer.save_model(str(model_dir)); tokenizer.save_pretrained(str(model_dir))
        prediction = trainer.predict(datasets["test"]); predicted = np.argmax(prediction.predictions, axis=-1)
        metrics = {**_metrics((prediction.predictions, splits["test"]["label"].to_numpy())), "n_test_samples": len(splits["test"]),
            "n_categories": len(encoder.classes_), "model_name": model_cfg["model_name"], "run_type": metadata["run_type"],
            "classification_report": classification_report(splits["test"]["label"], predicted, target_names=encoder.classes_, output_dict=True, zero_division=0)}
        write_json(output_dir / ("smoke_metrics.json" if smoke_test else "transformer_metrics.json"), metrics)
        pd.DataFrame({"job_id": splits["test"]["job_id"], "text_hash": splits["test"]["text_hash"], "actual": encoder.inverse_transform(splits["test"]["label"]), "predicted": encoder.inverse_transform(predicted)}).to_csv(output_dir / ("smoke_predictions.csv" if smoke_test else "transformer_predictions.csv"), index=False, encoding="utf-8-sig")
        import matplotlib.pyplot as plt, seaborn as sns
        sns.heatmap(confusion_matrix(splits["test"]["label"], predicted), cmap="Blues", annot=False); plt.tight_layout()
        plt.savefig(output_dir / ("smoke_confusion_matrix.png" if smoke_test else "transformer_confusion_matrix.png"), dpi=150); plt.close()
        metadata.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(output_dir / "run_metadata.json", metadata)
        files = {str(path.relative_to(output_dir)): hashlib.sha256(path.read_bytes()).hexdigest() for path in output_dir.rglob("*") if path.is_file() and "checkpoint-" not in str(path)}
        write_json(output_dir / "artifact_manifest.json", {"contract_version": "1.0", "run_type": metadata["run_type"], "files": files})
        return metrics
    except Exception:
        metadata.update(status="failed", completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(output_dir / "run_metadata.json", metadata)
        raise


def main(argv=None):
    args = parse_args(argv); config = load_transformer_config(args.config)
    output_dir = resolve_output_dir(config, args.output_dir, args.smoke_test)
    train_transformer(config, output_dir, args.smoke_test, args.resume_from_checkpoint)


if __name__ == "__main__": main()
