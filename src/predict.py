from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np

from src.preprocess import clean_text, clean_transformer_text
from src.utils import load_config, project_path

MISSING_MODEL = "Model not found. Train the selected model first."


def _top(classes, values):
    order = np.argsort(values)[::-1][:3]
    return [(str(classes[i]), float(values[i])) for i in order]


def predict_classical(text: str) -> list[tuple[str, float]]:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Input text is empty after preprocessing.")
    path = project_path("outputs/models/best_classical_model.joblib")
    if not path.exists():
        raise FileNotFoundError(MISSING_MODEL)
    artifact = joblib.load(path)
    model = artifact["classifier"]
    features = artifact["vectorizer"].transform([cleaned])
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(features)[0]
    else:
        values = np.asarray(model.decision_function(features)[0])
    return _top(model.classes_, values)


def predict_transformer(text: str, config: dict) -> list[tuple[str, float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cleaned = clean_transformer_text(text, config.get("preprocessing", {}).get("use_word_segmentation", False))
    if not cleaned:
        raise ValueError("Input text is empty after preprocessing.")
    path = project_path(config["outputs"]["transformer_model_dir"])
    mapping = project_path("outputs/models/label_mapping.json")
    if not path.exists() or not mapping.exists():
        raise FileNotFoundError(MISSING_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=config["model"]["max_length"])
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=1)[0].numpy()
    labels = json.loads(mapping.read_text(encoding="utf-8"))
    return _top([labels[str(i)] for i in range(len(labels))], probabilities)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-type", choices=["classical", "transformer"], default="classical")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        results = predict_classical(args.text) if args.model_type == "classical" else predict_transformer(args.text, config)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        return
    score_label = "Probability" if args.model_type == "transformer" or results[0][1] >= 0 else "Score"
    print(f"Predicted category: {results[0][0]}\n{score_label}: {results[0][1]:.2%}\nTop 3 categories:")
    for label, score in results:
        print(f"- {label}: {score:.2%}")


if __name__ == "__main__":
    main()
