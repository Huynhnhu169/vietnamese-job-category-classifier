from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset as TorchDataset

from src.load_data import load_jobs
from src.utils import ensure_parent, load_config, project_path, write_json


def _metrics(eval_pred):
    logits, labels = eval_pred
    predicted = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predicted), "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),
            "weighted_f1": f1_score(labels, predicted, average="weighted", zero_division=0)}


class TokenizedTextDataset(TorchDataset):
    """Native PyTorch dataset that avoids datasets' torchvision-backed formatter."""
    def __init__(self, texts: pd.Series, labels: pd.Series, tokenizer, max_length: int):
        self.encodings = tokenizer(texts.tolist(), truncation=True, max_length=max_length)
        self.labels = labels.astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def train_transformer(config: dict) -> dict:
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    jobs, using_sample, source = load_jobs(config, transformer_text=True)
    if using_sample:
        raise ValueError("Transformer training requires full VietJobs data; sample fallback is disabled by config.")
    encoder = LabelEncoder(); jobs["label"] = encoder.fit_transform(jobs["category"])
    label_path = ensure_parent("outputs/models/label_mapping.json")
    label_path.write_text(json.dumps({str(i): label for i, label in enumerate(encoder.classes_)}, ensure_ascii=False, indent=2), encoding="utf-8")
    train_val, test = train_test_split(jobs, test_size=config["split"]["test_size"], random_state=config["split"]["random_seed"], stratify=jobs["label"])
    val_share = config["split"]["val_size"] / (1 - config["split"]["test_size"])
    train, validation = train_test_split(train_val, test_size=val_share, random_state=config["split"]["random_seed"], stratify=train_val["label"])
    model_cfg, output_cfg = config["model"], config["outputs"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"])
        model_name = model_cfg["model_name"]
    except OSError:
        model_name = model_cfg["fallback_model_name"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    def dataset(frame):
        return TokenizedTextDataset(frame["text"], frame["label"], tokenizer, int(model_cfg["max_length"]))
    train_ds, val_ds, test_ds = dataset(train), dataset(validation), dataset(test)
    id2label = {i: label for i, label in enumerate(encoder.classes_)}; label2id = {label: i for i, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(encoder.classes_), id2label=id2label, label2id=label2id)
    output_dir = project_path(output_cfg["transformer_model_dir"])
    argument_kwargs = dict(output_dir=str(output_dir), num_train_epochs=model_cfg["num_train_epochs"],
        per_device_train_batch_size=model_cfg["train_batch_size"], per_device_eval_batch_size=model_cfg["eval_batch_size"],
        learning_rate=model_cfg["learning_rate"], weight_decay=model_cfg["weight_decay"],
        fp16=bool(model_cfg["fp16"] and torch.cuda.is_available()), save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model=model_cfg["metric_for_best_model"], greater_is_better=True,
        save_total_limit=1, report_to="none", logging_steps=50)
    argument_kwargs["eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"] = "epoch"
    # transformers v5 removed overwrite_output_dir, while older releases accept it.
    if "overwrite_output_dir" in inspect.signature(TrainingArguments).parameters:
        argument_kwargs["overwrite_output_dir"] = True
    # Cast config values defensively: YAML parsers may interpret scientific notation
    # such as `2e-5` as a string, while PyTorch requires a float learning rate.
    steps_per_epoch = max(1, (len(train_ds) + int(model_cfg["train_batch_size"]) - 1) // int(model_cfg["train_batch_size"]))
    argument_kwargs.update({
        "num_train_epochs": float(model_cfg["num_train_epochs"]),
        "per_device_train_batch_size": int(model_cfg["train_batch_size"]),
        "per_device_eval_batch_size": int(model_cfg["eval_batch_size"]),
        "learning_rate": float(model_cfg["learning_rate"]),
        "weight_decay": float(model_cfg["weight_decay"]),
        # New Transformers versions deprecate warmup_ratio; calculate the equivalent once.
        "warmup_steps": int(steps_per_epoch * float(model_cfg["num_train_epochs"]) * float(model_cfg["warmup_ratio"])),
    })
    args = TrainingArguments(**argument_kwargs)
    trainer_kwargs = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer), compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=model_cfg["early_stopping_patience"])])
    trainer_kwargs["processing_class" if "processing_class" in inspect.signature(Trainer).parameters else "tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    trainer.train(); trainer.save_model(str(output_dir)); tokenizer.save_pretrained(str(output_dir))
    prediction = trainer.predict(test_ds); predicted = np.argmax(prediction.predictions, axis=-1)
    probs = torch.softmax(torch.tensor(prediction.predictions), dim=1).numpy()
    metrics = {**_metrics((prediction.predictions, test["label"].to_numpy())), "n_test_samples": len(test), "n_categories": len(encoder.classes_),
               "dataset_source": str(source), "using_sample": False, "model_name": model_name,
               "classification_report": classification_report(test["label"], predicted, target_names=encoder.classes_, output_dict=True, zero_division=0)}
    write_json(output_cfg["metrics_path"], metrics)
    pd.DataFrame({"text": test["text"], "actual": encoder.inverse_transform(test["label"]), "predicted": encoder.inverse_transform(predicted), "confidence": probs.max(axis=1)}).to_csv(ensure_parent(output_cfg["predictions_path"]), index=False)
    import matplotlib.pyplot as plt, seaborn as sns
    plt.figure(figsize=(12,10)); sns.heatmap(confusion_matrix(test["label"], predicted), cmap="Blues", annot=False)
    plt.tight_layout(); plt.savefig(ensure_parent(output_cfg["confusion_matrix_path"]), dpi=150); plt.close()
    print(f"Transformer metrics: accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/transformer.yaml")
    train_transformer(load_config(parser.parse_args().config))
