from __future__ import annotations

import argparse
import warnings
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

from src.load_data import load_jobs
from src.utils import ensure_parent, load_config, project_path


def make_split(frame, config):
    split = config["split"]
    labels = frame["category"]
    counts = labels.value_counts()
    stratify = labels if split.get("stratify", True) and counts.min() >= 2 else None
    test_size = split["test_size"]
    if stratify is not None and int(round(len(frame) * test_size)) < labels.nunique():
        test_size = labels.nunique() / len(frame)
        warnings.warn(f"Small dataset: test_size adjusted to {test_size:.3f} to include each category.")
    return train_test_split(frame["text"], labels, test_size=test_size,
                            random_state=split["random_seed"], stratify=stratify)


def train(config: dict) -> dict:
    jobs, using_sample, source = load_jobs(config)
    if len(jobs) < 4 or jobs["category"].nunique() < 2:
        raise ValueError("Training needs at least 4 valid rows across at least two categories.")
    x_train, x_test, y_train, y_test = make_split(jobs, config)
    params = config["model"]
    min_df = min(params["min_df"], max(1, len(x_train) // 2))
    if min_df != params["min_df"]:
        warnings.warn(f"Small dataset: min_df reduced to {min_df}.")
    word_vectorizer = TfidfVectorizer(max_features=params["max_features"], ngram_range=tuple(params["ngram_range"]),
                                      min_df=min_df, max_df=params["max_df"], sublinear_tf=True)
    if params.get("use_char_tfidf", False):
        char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(params.get("char_ngram_range", [3, 5])),
                                          max_features=params.get("char_max_features", 30000),
                                          min_df=params.get("char_min_df", 3), sublinear_tf=True)
        vectorizer = FeatureUnion(
            [("word_tfidf", word_vectorizer), ("char_tfidf", char_vectorizer)],
            transformer_weights={"word_tfidf": 1.0, "char_tfidf": params.get("char_weight", 0.5)},
        )
    else:
        vectorizer = word_vectorizer
    classifier = LogisticRegression(class_weight=params.get("class_weight"), C=params.get("C", 1.0),
                                    max_iter=params["max_iter"], random_state=config["split"]["random_seed"])
    x_train_tfidf = vectorizer.fit_transform(x_train)
    classifier.fit(x_train_tfidf, y_train)
    artifact = {"vectorizer": vectorizer, "classifier": classifier, "classes": classifier.classes_.tolist(),
                "metadata": {"source": str(source), "using_sample": using_sample, "n_samples": len(jobs)}}
    model_path = ensure_parent(config["outputs"]["model_path"])
    joblib.dump(artifact, model_path)
    print(f"Model saved to {model_path}")
    print(f"Trained TF-IDF + Logistic Regression on {len(x_train)} rows; holdout rows: {len(x_test)}.")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a TF-IDF + Logistic Regression job classifier.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
