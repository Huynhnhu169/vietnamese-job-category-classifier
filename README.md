# Vietnamese Job Category Classifier

Vietnamese job-category classification over the VietJobs dataset, with leakage-safe data preparation and transparent classical baselines. Transformer fine-tuning code exists, but no Transformer result is claimed until training is completed on the fixed split.

## Corrected classical result

The Phase 1 benchmark removes exact duplicate text-label rows and excludes every canonical text hash associated with multiple labels before splitting.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.6012 | 0.5623 | 0.6024 |

The held-out test set contains 7,623 examples across 16 categories. These are observed post-cleanup results; the former 0.5244 macro-F1 result is retained only as a legacy pre-cleanup comparison in `reports/results.md`.

## Data integrity policy

- Normalize text to Unicode NFC and collapse whitespace.
- Construct one deterministic canonical text from title, description, skills, requirements, and experience.
- Hash canonical case-folded UTF-8 text with SHA-256.
- Keep one row per exact text-label pair.
- Remove all examples for a text hash associated with more than one category; never silently choose a majority label.
- Assign deterministic train/validation/test groups by text hash and write `data/processed/split_manifest.csv`.

The latest audit observed 48,092 input rows, 1,139 redundant exact duplicate rows, 4,186 conflicting hashes covering 9,341 rows, and 38,106 benchmark rows after cleanup. Generated conflict details and summaries are under `outputs/data_quality/` and are ignored by Git.

## Setup and verification

Python 3.11 is the supported local runtime. Runtime packages are pinned in `requirements.txt`; test dependencies are in `requirements-dev.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m src.train_classical --config configs/default.yaml
.\.venv\Scripts\python -m src.evaluate --config configs/default.yaml --model-type classical
.\.venv\Scripts\python -m src.predict --model-type classical --text "Tuyển thực tập sinh AI biết Python, SQL và xử lý ngôn ngữ tự nhiên"
```

Place VietJobs at `data/raw/VietJobs/VietJobs.csv`. The raw dataset, processed manifests, generated outputs, model artifacts, and virtual environments are excluded from Git.

## Models

- Classical comparison: DummyClassifier, TF-IDF + Logistic Regression, word/character TF-IDF + LinearSVC, SGDClassifier, and ComplementNB.
- Transformer path: `vinai/phobert-base`, with `xlm-roberta-base` as fallback. Run `notebooks/03_colab_transformer_training.ipynb` only against the same fixed split before comparing results.

## Known limitations

The 16 broad categories overlap semantically. A short title may be ambiguous, and classical probabilities are not yet calibrated; the CLI therefore reports classical outputs as scores. Phase 2 should add calibration, abstention, field ablations, and short-title evaluation.

Never commit API keys, the raw dataset, generated outputs, model checkpoints, `.joblib` files, SQLite databases, or personal applicant data.
