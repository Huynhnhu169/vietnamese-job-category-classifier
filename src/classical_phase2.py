from __future__ import annotations

import argparse
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from src.data_quality import assign_group_splits, canonical_job_text
from src.load_data import load_jobs
from src.metadata import write_training_metadata
from src.preprocess import clean_text
from src.utils import ensure_parent, load_config, project_path, write_json


MODEL_LABELS = {
    "dummy": "DummyClassifier",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "LinearSVC",
    "calibrated_linear_svc": "Calibrated LinearSVC",
    "sgd_classifier": "SGDClassifier",
    "complement_nb": "ComplementNB",
}


@dataclass
class FittedRun:
    vectorizer: Any
    classifier: Any
    classes: np.ndarray
    is_calibrated: bool
    model_id: str
    tfidf_id: str
    feature_set_id: str


def load_phase2_config(path: str = "configs/classical_phase2.yaml") -> dict:
    return load_config(path)


def build_experiment_text(frame: pd.DataFrame, feature_spec: dict) -> pd.Series:
    fields = list(feature_spec["fields"])
    missing = [field for field in fields if field not in frame.columns]
    if missing:
        raise ValueError(f"Feature set references missing columns: {missing}")
    weights = feature_spec.get("weights", {})
    return frame.apply(canonical_job_text, axis=1, text_columns=fields, text_weights=weights).map(clean_text)


def build_vectorizer(spec: dict):
    transformers = []
    weights = {}
    word = spec.get("word", {})
    if word.get("enabled", True):
        transformers.append(("word_tfidf", TfidfVectorizer(
            ngram_range=tuple(word["ngram_range"]), max_features=word["max_features"],
            min_df=word["min_df"], max_df=word["max_df"], sublinear_tf=word.get("sublinear_tf", True),
        )))
        weights["word_tfidf"] = 1.0
    char = spec.get("char", {})
    if char.get("enabled", False):
        transformers.append(("char_tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=tuple(char["ngram_range"]), max_features=char["max_features"],
            min_df=char["min_df"], sublinear_tf=char.get("sublinear_tf", True),
        )))
        weights["char_tfidf"] = float(char.get("weight", 0.5))
    if not transformers:
        raise ValueError("At least one TF-IDF branch must be enabled.")
    return FeatureUnion(transformers, transformer_weights=weights)


def build_model(model_id: str, seed: int, calibration_cv: int = 3):
    if model_id == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_id == "logistic_regression":
        return LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    if model_id == "linear_svc":
        return LinearSVC(class_weight="balanced", random_state=seed)
    if model_id == "calibrated_linear_svc":
        base = LinearSVC(class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(base, method="sigmoid", cv=calibration_cv)
    if model_id == "sgd_classifier":
        return SGDClassifier(loss="modified_huber", class_weight="balanced", max_iter=1500, random_state=seed)
    if model_id == "complement_nb":
        return ComplementNB()
    raise ValueError(f"Unknown model: {model_id}")


def classification_scores(y_true, prediction) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
    }


def probability_metrics(y_true, probabilities: np.ndarray, classes: np.ndarray, bins: int = 10) -> dict:
    class_to_index = {label: index for index, label in enumerate(classes)}
    one_hot = np.zeros_like(probabilities, dtype=float)
    for row, label in enumerate(y_true):
        one_hot[row, class_to_index[label]] = 1.0
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    confidence = probabilities.max(axis=1)
    predicted = classes[probabilities.argmax(axis=1)]
    correct = predicted == np.asarray(y_true)
    edges = np.linspace(0.0, 1.0, bins + 1)
    curve = []
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence >= lower) & (confidence < upper if index < bins - 1 else confidence <= upper)
        if not mask.any():
            continue
        bin_accuracy = float(correct[mask].mean())
        bin_confidence = float(confidence[mask].mean())
        fraction = float(mask.mean())
        ece += abs(bin_accuracy - bin_confidence) * fraction
        curve.append({"lower": float(lower), "upper": float(upper), "count": int(mask.sum()),
                      "accuracy": bin_accuracy, "confidence": bin_confidence})
    return {"multiclass_brier_score": brier, "expected_calibration_error": float(ece), "curve": curve}


def coverage_metrics(y_true, probabilities: np.ndarray, classes: np.ndarray, thresholds: list[float]) -> list[dict]:
    confidence = probabilities.max(axis=1)
    predictions = classes[probabilities.argmax(axis=1)]
    rows = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        row = {"threshold": float(threshold), "coverage": coverage, "accepted": int(accepted.sum())}
        if accepted.any():
            row.update(classification_scores(np.asarray(y_true)[accepted], predictions[accepted]))
        else:
            row.update({"accuracy": None, "macro_f1": None, "weighted_f1": None})
        rows.append(row)
    return rows


def select_threshold(rows: list[dict], baseline_accuracy: float, minimum_coverage: float, target_gain: float) -> dict:
    eligible = [row for row in rows if row["coverage"] >= minimum_coverage and row["accuracy"] is not None]
    if not eligible:
        return min(rows, key=lambda row: abs(row["threshold"] - 0.5))
    target = baseline_accuracy + target_gain
    meeting_target = [row for row in eligible if row["accuracy"] >= target]
    if meeting_target:
        return min(meeting_target, key=lambda row: row["threshold"])
    return max(eligible, key=lambda row: (row["accuracy"], row["coverage"]))


def _artifact_size_bytes(vectorizer, classifier) -> int:
    buffer = io.BytesIO()
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, buffer, compress=3)
    return int(buffer.tell())


def _latency_ms(vectorizer, classifier, texts: pd.Series, repeats: int) -> float:
    sample = texts.iloc[: min(256, len(texts))]
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        classifier.predict(vectorizer.transform(sample))
        durations.append((time.perf_counter() - start) * 1000 / len(sample))
    return float(np.median(durations))


def fit_and_evaluate(train_text, train_y, eval_text, eval_y, model_id: str, tfidf_spec: dict,
                     tfidf_id: str, feature_set_id: str, settings: dict, vectorizer=None,
                     train_features=None, eval_features=None) -> tuple[dict, FittedRun, np.ndarray | None]:
    if vectorizer is None:
        start = time.perf_counter()
        vectorizer = build_vectorizer(tfidf_spec)
        train_features = vectorizer.fit_transform(train_text)
        vectorizer_seconds = time.perf_counter() - start
    else:
        vectorizer_seconds = 0.0
    classifier = build_model(model_id, settings["random_seed"], settings["calibration_cv"])
    model_start = time.perf_counter()
    classifier.fit(train_features, train_y)
    model_seconds = time.perf_counter() - model_start
    if eval_features is None:
        eval_features = vectorizer.transform(eval_text)
    prediction = classifier.predict(eval_features)
    probabilities = classifier.predict_proba(eval_features) if hasattr(classifier, "predict_proba") else None
    is_calibrated = model_id == "calibrated_linear_svc"
    row = {
        "experiment_id": settings["id"], "feature_set": feature_set_id, "input_fields": "|".join(settings["feature_fields"]),
        "tfidf_id": tfidf_id, "model_id": model_id, "model": MODEL_LABELS[model_id],
        **classification_scores(eval_y, prediction), "vectorizer_fit_seconds": float(vectorizer_seconds),
        "model_fit_seconds": float(model_seconds), "training_seconds": float(vectorizer_seconds + model_seconds),
        "inference_ms_per_sample": _latency_ms(vectorizer, classifier, eval_text, settings["latency_repeats"]),
        "artifact_size_bytes": _artifact_size_bytes(vectorizer, classifier), "is_calibrated": is_calibrated,
        "output_type": "probability" if is_calibrated else "score",
    }
    if probabilities is not None:
        calibration = probability_metrics(np.asarray(eval_y), probabilities, classifier.classes_, settings["calibration_bins"])
        row.update({"brier_score": calibration["multiclass_brier_score"], "ece": calibration["expected_calibration_error"]})
    else:
        row.update({"brier_score": None, "ece": None})
    fitted = FittedRun(vectorizer, classifier, classifier.classes_, is_calibrated, model_id, tfidf_id, feature_set_id)
    return row, fitted, probabilities


def _save_reliability_plot(curve: list[dict], path: str | Path) -> None:
    target = ensure_parent(path)
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    if curve:
        plt.plot([row["confidence"] for row in curve], [row["accuracy"] for row in curve], marker="o", label="Selected model")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability diagram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(target, dpi=150)
    plt.close()


def run_phase2(base_config_path: str, phase2_config_path: str, resume_comparison: bool = False) -> dict:
    base_config = load_config(base_config_path)
    phase2 = load_phase2_config(phase2_config_path)
    settings = phase2["experiment"]
    jobs, using_sample, source = load_jobs(base_config)
    jobs = assign_group_splits(jobs, base_config)
    if jobs.groupby("text_hash")["split"].nunique().max() != 1:
        raise AssertionError("Fixed split leakage detected.")
    split_manifest = project_path(base_config["split"]["manifest_path"])
    if not split_manifest.exists():
        raise FileNotFoundError(f"Fixed split manifest is missing: {split_manifest}")
    manifest = pd.read_csv(split_manifest, encoding="utf-8-sig")
    expected = jobs.set_index("text_hash")["split"].sort_index()
    observed = manifest.set_index("text_hash")["split"].sort_index()
    if not expected.equals(observed):
        raise ValueError("Current deterministic assignment does not match the fixed split manifest.")

    output_dir = project_path(phase2["outputs"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_mask, validation_mask, test_mask = (jobs["split"] == name for name in ("train", "validation", "test"))
    full_id = "full_configured_text"
    full_spec = phase2["feature_sets"][full_id]
    full_text = build_experiment_text(jobs, full_spec)
    comparison_rows = []
    fitted_candidates: dict[tuple[str, str], tuple[FittedRun, np.ndarray | None]] = {}
    comparison_path = output_dir / "model_comparison_validation.csv"
    if resume_comparison and comparison_path.exists():
        comparison = pd.read_csv(comparison_path, encoding="utf-8-sig")
        comparison_rows = comparison.to_dict(orient="records")
    else:
      for tfidf in phase2["tfidf_candidates"]:
        vectorizer_start = time.perf_counter()
        shared_vectorizer = build_vectorizer(tfidf)
        shared_train_features = shared_vectorizer.fit_transform(full_text[train_mask])
        shared_validation_features = shared_vectorizer.transform(full_text[validation_mask])
        shared_vectorizer_seconds = time.perf_counter() - vectorizer_start
        for model_id in phase2["models"]:
            run_settings = {**settings, "feature_fields": full_spec["fields"]}
            row, fitted, probabilities = fit_and_evaluate(
                full_text[train_mask], jobs.loc[train_mask, "category"], full_text[validation_mask],
                jobs.loc[validation_mask, "category"], model_id, tfidf, tfidf["id"], full_id, run_settings,
                vectorizer=shared_vectorizer, train_features=shared_train_features,
                eval_features=shared_validation_features,
            )
            row["vectorizer_fit_seconds"] = float(shared_vectorizer_seconds)
            row["training_seconds"] += float(shared_vectorizer_seconds)
            comparison_rows.append(row)
            fitted_candidates[(tfidf["id"], model_id)] = (fitted, probabilities)
            print(f"validation {tfidf['id']} {model_id}: macro_f1={row['macro_f1']:.4f}")
      comparison = pd.DataFrame(comparison_rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    comparison.to_csv(output_dir / "model_comparison_validation.csv", index=False, encoding="utf-8-sig")
    write_json(output_dir / "model_comparison_validation.json", {"experiment_id": settings["id"], "rows": comparison_rows})

    calibrated = comparison[comparison["is_calibrated"] == True]  # noqa: E712
    selected_candidate = calibrated.sort_values(
        ["macro_f1", "ece", "inference_ms_per_sample"], ascending=[False, True, True]
    ).iloc[0] if not calibrated.empty else comparison.iloc[0]
    selected_model_id = str(selected_candidate["model_id"])
    selected_tfidf_id = str(selected_candidate["tfidf_id"])
    selected_tfidf = next(item for item in phase2["tfidf_candidates"] if item["id"] == selected_tfidf_id)

    ablation_validation_rows = []
    validation_ablation_runs = {}
    for feature_id, feature_spec in phase2["feature_sets"].items():
        texts = build_experiment_text(jobs, feature_spec)
        run_settings = {**settings, "feature_fields": feature_spec["fields"]}
        row, fitted, probabilities = fit_and_evaluate(texts[train_mask], jobs.loc[train_mask, "category"], texts[validation_mask],
                                     jobs.loc[validation_mask, "category"], selected_model_id, selected_tfidf,
                                     selected_tfidf_id, feature_id, run_settings)
        ablation_validation_rows.append(row)
        validation_ablation_runs[feature_id] = (fitted, probabilities)
        print(f"ablation validation {feature_id}: macro_f1={row['macro_f1']:.4f}")
    ablation_validation = pd.DataFrame(ablation_validation_rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    selected_feature_id = str(ablation_validation.iloc[0]["feature_set"])

    train_validation_mask = train_mask | validation_mask
    ablation_test_rows = []
    final_fitted = None
    final_probabilities = None
    final_prediction = None
    for feature_id, feature_spec in phase2["feature_sets"].items():
        texts = build_experiment_text(jobs, feature_spec)
        run_settings = {**settings, "feature_fields": feature_spec["fields"]}
        row, fitted, probabilities = fit_and_evaluate(
            texts[train_validation_mask], jobs.loc[train_validation_mask, "category"], texts[test_mask],
            jobs.loc[test_mask, "category"], selected_model_id, selected_tfidf, selected_tfidf_id, feature_id, run_settings,
        )
        row["selection_status"] = "selected_on_validation" if feature_id == selected_feature_id else "reported_after_selection"
        ablation_test_rows.append(row)
        if feature_id == selected_feature_id:
            final_fitted, final_probabilities = fitted, probabilities
            final_prediction = fitted.classifier.predict(fitted.vectorizer.transform(texts[test_mask]))
    ablation_validation.to_csv(output_dir / "ablation_validation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ablation_test_rows).to_csv(output_dir / "ablation_test.csv", index=False, encoding="utf-8-sig")
    write_json(output_dir / "ablation_results.json", {"validation": ablation_validation_rows, "test": ablation_test_rows})

    if final_fitted is None or final_probabilities is None:
        raise RuntimeError("The selected final model must expose calibrated probabilities.")
    validation_run, validation_probabilities = validation_ablation_runs[selected_feature_id]
    if validation_probabilities is None:
        raise RuntimeError("Threshold selection requires probabilities from the calibrated validation model.")
    validation_y = jobs.loc[validation_mask, "category"].to_numpy()
    validation_coverage = coverage_metrics(validation_y, validation_probabilities, validation_run.classes, settings["thresholds"])
    baseline_validation_accuracy = float(selected_candidate["accuracy"])
    threshold_row = select_threshold(validation_coverage, baseline_validation_accuracy, settings["minimum_coverage"], settings["target_accuracy_gain"])
    selected_threshold = float(threshold_row["threshold"])
    test_coverage = coverage_metrics(jobs.loc[test_mask, "category"].to_numpy(), final_probabilities, final_fitted.classes, [selected_threshold])[0]
    write_json(output_dir / "coverage_validation.json", {"rows": validation_coverage, "selected": threshold_row})
    write_json(output_dir / "coverage_test.json", {"threshold": selected_threshold, "result": test_coverage})

    calibration = probability_metrics(jobs.loc[test_mask, "category"].to_numpy(), final_probabilities, final_fitted.classes, settings["calibration_bins"])
    pd.DataFrame(calibration["curve"]).to_csv(output_dir / "calibration_curve_test.csv", index=False, encoding="utf-8-sig")
    write_json(output_dir / "calibration_test.json", calibration)
    _save_reliability_plot(calibration["curve"], output_dir / "calibration_curve_test.png")
    labels = final_fitted.classes
    matrix = confusion_matrix(jobs.loc[test_mask, "category"], final_prediction, labels=labels)
    plt.figure(figsize=(13, 11))
    sns.heatmap(matrix, cmap="Blues", xticklabels=labels, yticklabels=labels, annot=False)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(output_dir / "selected_confusion_matrix.png", dpi=150)
    plt.close()

    final_row = next(row for row in ablation_test_rows if row["feature_set"] == selected_feature_id)
    report = classification_report(jobs.loc[test_mask, "category"], final_prediction, output_dict=True, zero_division=0)
    metadata = write_training_metadata(base_config, source)
    metadata.update({
        "phase2_experiment_id": settings["id"], "phase2_config": phase2,
        "selected_model_id": selected_model_id, "selected_tfidf_id": selected_tfidf_id,
        "selected_feature_set": selected_feature_id, "selected_input_fields": phase2["feature_sets"][selected_feature_id]["fields"],
        "is_calibrated": True, "output_type": "probability", "abstention_threshold": selected_threshold,
        "split_manifest_sha256": __import__("hashlib").sha256(split_manifest.read_bytes()).hexdigest(),
    })
    artifact = {
        "vectorizer": final_fitted.vectorizer, "classifier": final_fitted.classifier,
        "classes": final_fitted.classes.tolist(), "model_name": MODEL_LABELS[selected_model_id],
        "model_id": selected_model_id, "feature_set_id": selected_feature_id,
        "feature_spec": phase2["feature_sets"][selected_feature_id], "is_calibrated": True,
        "output_type": "probability", "abstention_threshold": selected_threshold, "metadata": metadata,
    }
    model_path = ensure_parent(phase2["outputs"]["model_path"])
    joblib.dump(artifact, model_path, compress=3)
    write_json(phase2["outputs"]["metadata_path"], metadata)
    summary = {
        "experiment_id": settings["id"], "selection_split": "validation", "final_evaluation_split": "test",
        "using_sample": using_sample, "selected_model": MODEL_LABELS[selected_model_id],
        "selected_model_id": selected_model_id, "selected_tfidf_id": selected_tfidf_id,
        "selected_feature_set": selected_feature_id, "input_fields": phase2["feature_sets"][selected_feature_id]["fields"],
        **{key: final_row[key] for key in ("accuracy", "macro_f1", "weighted_f1", "training_seconds", "inference_ms_per_sample", "artifact_size_bytes")},
        "brier_score": calibration["multiclass_brier_score"], "ece": calibration["expected_calibration_error"],
        "abstention_threshold": selected_threshold, "coverage_at_threshold": test_coverage,
        "n_train": int(train_mask.sum()), "n_validation": int(validation_mask.sum()), "n_test": int(test_mask.sum()),
        "classification_report": report,
    }
    write_json(output_dir / "phase2_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--phase2-config", default="configs/classical_phase2.yaml")
    parser.add_argument("--resume-comparison", action="store_true")
    arguments = parser.parse_args()
    run_phase2(arguments.config, arguments.phase2_config, arguments.resume_comparison)
