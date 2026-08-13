from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn

from src.preprocess import clean_text, clean_transformer_text
from src.utils import load_config, project_path

MISSING_MODEL = "Model not found. Train the selected model first."
ABSTENTION_MESSAGE = "Không đủ độ tin cậy để phân loại"
MOJIBAKE_MARKERS = ("Ã", "Â", "Ä", "Æ", "á»", "áº")


@dataclass(frozen=True)
class PredictionResult:
    predicted_category: str | None
    top_predictions: list[tuple[str, float]]
    value_label: str
    is_probability: bool
    abstained: bool
    message: str
    threshold: float | None


def _top(classes, values) -> list[tuple[str, float]]:
    order = np.argsort(values)[::-1][:3]
    return [(str(classes[index]), float(values[index])) for index in order]


def validate_artifact_compatibility(artifact: dict) -> None:
    metadata = artifact.get("metadata", {})
    trained = metadata.get("library_versions", {}).get("scikit_learn")
    if trained and trained != sklearn.__version__:
        raise RuntimeError(
            f"Incompatible scikit-learn version: artifact={trained}, runtime={sklearn.__version__}. Retrain in the pinned environment."
        )
    required = {"vectorizer", "classifier", "classes"}
    if missing := required.difference(artifact):
        raise ValueError(f"Invalid model artifact; missing keys: {sorted(missing)}")


def _looks_corrupted(text: str) -> bool:
    return sum(text.count(marker) for marker in MOJIBAKE_MARKERS) >= 2


def classify_classical(text: str, artifact_path: str | Path | None = None) -> PredictionResult:
    if _looks_corrupted(str(text)):
        raise ValueError("Input appears to contain mojibake/corrupted Vietnamese text. Please provide UTF-8 text.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Input text is empty after preprocessing.")
    path = project_path(artifact_path or "outputs/models/phase2_selected_classical.joblib")
    if not path.exists():
        legacy = project_path("outputs/models/best_classical_model.joblib")
        path = legacy if artifact_path is None and legacy.exists() else path
    if not path.exists():
        raise FileNotFoundError(MISSING_MODEL)
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=sklearn.exceptions.InconsistentVersionWarning)
        artifact = joblib.load(path)
    validate_artifact_compatibility(artifact)
    model = artifact["classifier"]
    features = artifact["vectorizer"].transform([cleaned])
    is_calibrated = bool(artifact.get("is_calibrated", False))
    if is_calibrated:
        if not hasattr(model, "predict_proba"):
            raise ValueError("Artifact is marked calibrated but classifier has no predict_proba().")
        values = np.asarray(model.predict_proba(features)[0])
        value_label = "probability"
    else:
        if hasattr(model, "decision_function"):
            values = np.atleast_1d(np.asarray(model.decision_function(features)[0]))
            if len(model.classes_) == 2 and len(values) == 1:
                values = np.asarray([-values[0], values[0]])
        elif hasattr(model, "predict_proba"):
            values = np.asarray(model.predict_proba(features)[0])
        else:
            predicted = str(model.predict(features)[0])
            values = np.asarray([1.0 if label == predicted else 0.0 for label in model.classes_])
        value_label = "score"
    top = _top(model.classes_, values)
    threshold = float(artifact["abstention_threshold"]) if is_calibrated and artifact.get("abstention_threshold") is not None else None
    abstained = bool(threshold is not None and top[0][1] < threshold)
    return PredictionResult(
        predicted_category=None if abstained else top[0][0], top_predictions=top,
        value_label=value_label, is_probability=is_calibrated, abstained=abstained,
        message=ABSTENTION_MESSAGE if abstained else "Phân loại thành công", threshold=threshold,
    )


def predict_classical(text: str) -> list[tuple[str, float]]:
    """Backward-compatible top-three API; use classify_classical for uncertainty metadata."""
    return classify_classical(text).top_predictions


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
    return _top([labels[str(index)] for index in range(len(labels))], probabilities)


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
    try:
        if args.model_type == "classical":
            result = classify_classical(args.text)
            print(result.message)
            print(f"Predicted category: {result.predicted_category or 'ABSTAIN'}")
            print(f"Top {result.value_label}: {result.top_predictions[0][1]:.4f}")
            print(f"Threshold: {result.threshold}" if result.threshold is not None else "Threshold: unavailable for uncalibrated model")
            print(f"Top 3 categories ({result.value_label}):")
            for label, value in result.top_predictions:
                print(f"- {label}: {value:.4f}")
        else:
            results = predict_transformer(args.text, load_config(args.config))
            print(f"Predicted category: {results[0][0]}\nProbability: {results[0][1]:.2%}")
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(error)


if __name__ == "__main__":
    main()
