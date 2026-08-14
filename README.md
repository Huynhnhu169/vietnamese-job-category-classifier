# Vietnamese Job Category Classifier

Leakage-safe Vietnamese job classification with explicit calibration, uncertainty handling, and reproducible field ablations. Transformer training, retrieval, RAG, and re-ranking are not complete and are not claimed.

## Phase 2 observed result

| Selected deployment model | Accuracy | Macro F1 | Weighted F1 | ECE |
|---|---:|---:|---:|---:|
| Calibrated LinearSVC | 0.5759 | 0.5039 | 0.5742 | 0.0620 |

The fixed test set contains 7,623 examples across 16 categories. Model, TF-IDF configuration, feature set, and abstention threshold were selected on the fixed validation split before final test evaluation.

Logistic Regression achieved the best raw validation macro-F1 (0.5777). Calibrated LinearSVC was selected for deployment because it provides explicitly calibrated probabilities and supports honest abstention. Uncalibrated models expose scores, never softmax-derived probabilities.

At probability threshold 0.40, test coverage is 72.90%, accepted-example accuracy is 64.57%, and accepted-example macro-F1 is 0.5492. Below the threshold the system returns `Khong du do tin cay de phan loai` (the CLI displays the Vietnamese UTF-8 equivalent).

## Reproduce

Python 3.11 and dependency versions in `requirements.txt` are supported.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m src.classical_phase2 --config configs/default.yaml --phase2-config configs/classical_phase2.yaml
.\.venv\Scripts\python -m src.predict --model-type classical --text "Tuyen ky su AI biet Python va SQL"
```

Generated comparison, ablation, calibration, coverage, confusion-matrix, edge-case, metadata, and model artifacts are written under `outputs/`. Raw data, processed manifests, generated outputs, and model files are excluded from Git.

## Phase 2 experiments

The same deterministic leakage-safe split is used throughout:

- Title only: `title`.
- Description only: `description`.
- Title + technical skills: `title`, `technical_skills`.
- Title + skills + requirements: `title`, combined `skills`, `requirements`.
- Full configured text: `title`, `description`, combined `skills`, `requirements`, `experience`.

The validation comparison includes DummyClassifier, Logistic Regression, LinearSVC, Calibrated LinearSVC, SGDClassifier, and ComplementNB. Two bounded word/character TF-IDF configurations are declared in `configs/classical_phase2.yaml`.

## Data integrity policy

- Normalize text to Unicode NFC and collapse whitespace.
- Construct one deterministic canonical text and SHA-256 hash.
- Keep one exact text-label pair and remove every hash associated with multiple categories.
- Assign deterministic train/validation/test groups by canonical hash.
- Verify the assignment against `data/processed/split_manifest.csv` before Phase 2 runs.

The audit observed 48,092 input rows, 1,139 redundant duplicate rows, 4,186 conflicting hashes covering 9,341 rows, and 38,106 benchmark rows after cleanup.

## Limitations

The 16 broad categories overlap. Calibration improves confidence semantics but costs raw macro-F1 and artifact size. Short and out-of-domain inputs may abstain; mojibake and empty inputs are rejected. The existing Streamlit app has not yet been migrated to the Phase 2 result-object API; use the CLI or `classify_classical()` for verified uncertainty behavior.

Never commit API keys, raw data, generated outputs, model checkpoints, `.joblib` files, SQLite databases, or personal applicant data.

## Phase 3A: Colab preparation

The Transformer CLI now consumes the Phase 1 fixed split manifest directly and validates dataset/manifest SHA-256 fingerprints before model loading. It does not create a new random split. Local preparation is complete, but PhoBERT has not been trained and no Transformer metric is claimed.

Use [the exact Colab runbook](docs/COLAB_PHASE3A_RUNBOOK.md) and `notebooks/03_colab_transformer_training.ipynb`. Smoke mode uses stratified per-class subsets and a tiny model under an isolated Drive directory; official outputs and resumable checkpoints are written directly to a separate Drive directory.
