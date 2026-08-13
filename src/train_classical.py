from __future__ import annotations

import argparse
from datetime import date
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from src.data_quality import assign_group_splits, write_split_manifest
from src.load_data import load_jobs
from src.metadata import write_training_metadata
from src.utils import ensure_parent, load_config, project_path, write_json


def split_jobs(jobs: pd.DataFrame, config: dict):
    assigned = assign_group_splits(jobs, config)
    write_split_manifest(assigned, config['split'].get('manifest_path', 'data/processed/split_manifest.csv'))
    train = assigned[assigned['split'].isin(['train', 'validation'])]
    test = assigned[assigned['split'] == 'test']
    return train['text'], test['text'], train['category'], test['category']
    return train_test_split(jobs["text"], jobs["category"], test_size=config["split"]["test_size"],
                            random_state=config["split"]["random_seed"], stratify=jobs["category"])


def _scores(y_true, prediction) -> dict:
    return {"accuracy": float(accuracy_score(y_true, prediction)), "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0))}


def train_classical(config: dict) -> dict:
    jobs, using_sample, source = load_jobs(config)
    write_training_metadata(config, source)
    x_train, x_test, y_train, y_test = split_jobs(jobs, config)
    params = config["model"]
    vectorizer = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=tuple(params["ngram_range"]), max_features=params["max_features"], min_df=params["min_df"], max_df=params["max_df"], sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, min_df=3, sublinear_tf=True)),
    ], transformer_weights={"word_tfidf": 1.0, "char_tfidf": 0.5})
    train_features, test_features = vectorizer.fit_transform(x_train), vectorizer.transform(x_test)
    models = {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "TF-IDF + Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config["split"]["random_seed"]),
        "TF-IDF word_char + LinearSVC": LinearSVC(class_weight="balanced", random_state=config["split"]["random_seed"]),
        "TF-IDF + SGDClassifier": SGDClassifier(loss="modified_huber", class_weight="balanced", max_iter=1500, random_state=config["split"]["random_seed"]),
        "TF-IDF + ComplementNB": ComplementNB(),
    }
    results, fitted = [], {}
    for name, model in models.items():
        model.fit(train_features, y_train)
        prediction = model.predict(test_features)
        row = {"model": name, **_scores(y_test, prediction)}
        results.append(row); fitted[name] = model
        print(f"{name}: accuracy={row['accuracy']:.4f}, macro_f1={row['macro_f1']:.4f}")
    comparison = pd.DataFrame(results).sort_values(["macro_f1", "accuracy"], ascending=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    best_prediction = best_model.predict(test_features)
    metrics = {**comparison.iloc[0].drop("model").to_dict(), "best_model": best_name, "n_test_samples": len(y_test),
               "n_categories": jobs.category.nunique(), "dataset_source": str(source), "using_sample": using_sample,
               "classification_report": classification_report(y_test, best_prediction, output_dict=True, zero_division=0)}
    output_model = ensure_parent("outputs/models/best_classical_model.joblib")
    joblib.dump({"vectorizer": vectorizer, "classifier": best_model, "classes": best_model.classes_.tolist(), "model_name": best_name}, output_model)
    write_json("outputs/evaluation/classical_metrics.json", metrics)
    ensure_parent("outputs/evaluation/model_comparison.csv")
    comparison.to_csv(project_path("outputs/evaluation/model_comparison.csv"), index=False)
    labels = best_model.classes_
    matrix = confusion_matrix(y_test, best_prediction, labels=labels)
    plt.figure(figsize=(12, 10)); sns.heatmap(matrix, cmap="Blues", xticklabels=labels, yticklabels=labels, annot=False)
    plt.xticks(rotation=90); plt.tight_layout(); plt.savefig(ensure_parent("outputs/evaluation/classical_confusion_matrix.png"), dpi=150); plt.close()
    print(f"Best classical model: {best_name}; saved to {output_model}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/default.yaml")
    train_classical(load_config(parser.parse_args().config))
