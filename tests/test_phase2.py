import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.classical_phase2 import (
    build_experiment_text,
    coverage_metrics,
    probability_metrics,
    select_threshold,
)
from src.predict import classify_classical, validate_artifact_compatibility


def test_feature_selection_uses_exact_declared_fields():
    frame = pd.DataFrame([{
        "title": "Kỹ sư AI", "description": "Không được dùng", "technical_skills": "Python",
        "skills": "Python giao tiếp", "requirements": "Hai năm", "experience": "2 năm",
    }])
    text = build_experiment_text(frame, {"fields": ["title", "technical_skills"], "weights": {"title": 2}})
    assert text.iloc[0] == "kỹ sư ai kỹ sư ai python"
    assert "không được dùng" not in text.iloc[0]


def test_probability_metrics_and_coverage_are_bounded():
    y_true = np.array(["a", "b", "a", "b"])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.55, 0.45], [0.6, 0.4]])
    metrics = probability_metrics(y_true, probabilities, np.array(["a", "b"]), bins=5)
    assert 0 <= metrics["multiclass_brier_score"] <= 2
    assert 0 <= metrics["expected_calibration_error"] <= 1
    rows = coverage_metrics(y_true, probabilities, np.array(["a", "b"]), [0.5, 0.8])
    assert rows[0]["coverage"] >= rows[1]["coverage"]


def test_threshold_selection_never_violates_minimum_coverage():
    rows = [
        {"threshold": 0.4, "coverage": 0.9, "accuracy": 0.7},
        {"threshold": 0.6, "coverage": 0.7, "accuracy": 0.8},
        {"threshold": 0.8, "coverage": 0.3, "accuracy": 0.95},
    ]
    selected = select_threshold(rows, baseline_accuracy=0.7, minimum_coverage=0.6, target_gain=0.05)
    assert selected["threshold"] == 0.6


def _write_artifact(path, calibrated: bool, threshold: float | None = None):
    texts = ["kỹ sư python", "nhân viên bán hàng", "lập trình ai", "chăm sóc khách hàng"]
    labels = ["it", "sales", "it", "sales"]
    vectorizer = TfidfVectorizer().fit(texts)
    features = vectorizer.transform(texts)
    classifier = LogisticRegression(random_state=42).fit(features, labels) if calibrated else LinearSVC(random_state=42).fit(features, labels)
    artifact = {
        "vectorizer": vectorizer, "classifier": classifier, "classes": classifier.classes_.tolist(),
        "is_calibrated": calibrated, "abstention_threshold": threshold,
        "metadata": {"library_versions": {"scikit_learn": sklearn.__version__}},
    }
    joblib.dump(artifact, path)


def test_uncalibrated_model_reports_score(tmp_path):
    path = tmp_path / "model.joblib"
    _write_artifact(path, calibrated=False)
    result = classify_classical("kỹ sư AI Python", path)
    assert result.value_label == "score"
    assert result.is_probability is False
    assert result.threshold is None


def test_calibrated_model_can_abstain(tmp_path):
    path = tmp_path / "model.joblib"
    _write_artifact(path, calibrated=True, threshold=0.99)
    result = classify_classical("một nội dung rất ngắn", path)
    assert result.value_label == "probability"
    assert result.abstained is True
    assert result.predicted_category is None


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_input_is_rejected(tmp_path, text):
    path = tmp_path / "model.joblib"
    _write_artifact(path, calibrated=True, threshold=0.5)
    with pytest.raises(ValueError, match="empty"):
        classify_classical(text, path)


def test_mojibake_input_is_rejected(tmp_path):
    path = tmp_path / "model.joblib"
    _write_artifact(path, calibrated=True, threshold=0.5)
    with pytest.raises(ValueError, match="mojibake"):
        classify_classical("TuyÃ¡Â»Æ’n nhÃ¢n viÃªn", path)


def test_artifact_version_mismatch_is_rejected():
    artifact = {"vectorizer": object(), "classifier": object(), "classes": [],
                "metadata": {"library_versions": {"scikit_learn": "0.0.0"}}}
    with pytest.raises(RuntimeError, match="Incompatible"):
        validate_artifact_compatibility(artifact)
