from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_quality import audit_and_resolve, canonical_job_text, normalize_unicode, stable_text_hash
from src.preprocess import clean_text, clean_transformer_text
from src.utils import console_json, load_config, project_path

STANDARD_COLUMNS = [
    "job_id", "title", "description", "category", "salary", "salary_min", "salary_max", "salary_avg",
    "location", "contract_type", "technical_skills", "skills", "requirements", "benefits", "experience",
]
DEFAULT_MAPPING = {
    "title": "job_title", "description": "description", "category": "category", "salary": "salary",
    "location": "location", "technical_skills": "technical_skills",
    "contract_type": "contract_type", "salary_min": "salary_min", "salary_max": "salary_max", "salary_avg": "salary_avg",
    "skills": ["technical_skills", "soft_skills", "languages_required"],
    "requirements": ["requirements_text", "qualifications"], "benefits": "benefits", "experience": "experience_required",
}


def _read_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    if path.suffix.lower() == ".json":
        return pd.read_json(path, encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return pd.read_json(path, lines=True, encoding="utf-8")
    raise ValueError(f"Unsupported dataset format: {path.suffix}. Use CSV, JSON, or JSONL.")


def _combine(frame: pd.DataFrame, sources: str | list[str], fallback: str) -> pd.Series:
    names = [sources] if isinstance(sources, str) else sources
    available = [name for name in names if name in frame.columns] or ([fallback] if fallback in frame.columns else [])
    if not available:
        return pd.Series("", index=frame.index, dtype="object")
    return frame[available].fillna("").astype(str).agg(" ".join, axis=1).str.strip()


def load_jobs(config: dict, prefer_sample: bool = False, transformer_text: bool = False) -> tuple[pd.DataFrame, bool, Path]:
    data_cfg = config["data"]
    raw_path, sample_path = project_path(data_cfg["raw_path"]), project_path(data_cfg["sample_path"])
    allow_sample = data_cfg.get("use_sample_if_raw_missing", True)
    source = sample_path if prefer_sample else raw_path if raw_path.exists() else sample_path if allow_sample else raw_path
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    raw = _read_file(source)
    using_sample, raw_rows = source == sample_path, len(raw)
    mapping = {**DEFAULT_MAPPING, **data_cfg.get("column_mapping", {})}
    jobs = pd.DataFrame(index=raw.index)
    for field in STANDARD_COLUMNS:
        jobs[field] = (raw[field] if field == "job_id" and field in raw.columns else
                       range(1, raw_rows + 1) if field == "job_id" else _combine(raw, mapping.get(field, field), field))
    label_column = data_cfg.get("label_column", "category")
    jobs["category"] = _combine(raw, mapping.get(label_column, label_column), label_column).map(normalize_unicode)
    configured_columns = [col for col in data_cfg.get("text_columns", ["title", "description"]) if col in jobs.columns]
    if not configured_columns:
        raise ValueError("No configured text columns are available after column mapping.")
    for column in set(configured_columns + ["technical_skills"]):
        jobs[column] = jobs[column].map(normalize_unicode)
    hash_weights = data_cfg.get("text_weights", {})
    jobs["canonical_text"] = jobs.apply(canonical_job_text, axis=1, text_columns=configured_columns, text_weights=hash_weights)
    jobs["text_hash"] = jobs["canonical_text"].map(stable_text_hash)
    cleaner = clean_transformer_text if transformer_text else clean_text
    use_segment = config.get("preprocessing", {}).get("use_word_segmentation", False)
    model_text = jobs.apply(canonical_job_text, axis=1, text_columns=configured_columns, text_weights={}) if transformer_text else jobs["canonical_text"]
    jobs["text"] = model_text.map(lambda value: cleaner(value, use_segment) if transformer_text else cleaner(value))
    jobs = jobs[jobs["category"].ne("") & jobs["text"].ne("")].copy()
    filtering = config.get("filtering", {})
    if filtering.get("data_quality_enabled", True):
        jobs, quality_report = audit_and_resolve(jobs, filtering.get("report_dir", "outputs/data_quality"))
        console_json(quality_report, 'Data quality: ')
    minimum = int(filtering.get("min_samples_per_class", data_cfg.get("min_class_samples", 1)))
    counts = jobs["category"].value_counts()
    jobs = jobs[jobs["category"].isin(counts[counts >= minimum].index)].copy()
    top_k = filtering.get("top_k_categories")
    if top_k:
        jobs = jobs[jobs["category"].isin(jobs["category"].value_counts().head(int(top_k)).index)].copy()
    maximum = filtering.get("max_samples_per_class")
    if maximum:
        jobs = jobs.groupby("category", group_keys=False).sample(n=int(maximum), random_state=config["split"]["random_seed"], replace=False)
    kind, display = ("sample dataset only", data_cfg["sample_path"]) if using_sample else ("full dataset", data_cfg["raw_path"])
    print(f"Using {kind}: {display}, rows={raw_rows}")
    print(f"Columns found: {', '.join(raw.columns)}")
    print(f"Text columns used: {', '.join(configured_columns)}")
    print(f"Rows after cleaning: {len(jobs)}; categories: {jobs['category'].nunique()}")
    console_json(jobs["category"].value_counts().to_dict(), 'Category distribution: ')
    return jobs.reset_index(drop=True), using_sample, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    frame, sample, path = load_jobs(load_config(args.config), args.sample)
    print(f"Loaded {len(frame)} rows from {path}; sample={sample}")
