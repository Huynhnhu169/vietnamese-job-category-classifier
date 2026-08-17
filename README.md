# Vietnamese Job Intelligence System

Portfolio-ready, leakage-safe Vietnamese job classification, hybrid retrieval,
cross-encoder re-ranking, and citation-grounded career insights. The classifier
remains authoritative; retrieval and generation provide supporting evidence.

No public deployment URL is claimed. Reproduction, architecture, artifact, and deployment guidance is consolidated in `docs/PROJECT_GUIDE.md`; observed evidence is consolidated in `reports/PORTFOLIO_REPORT.md`.

The implemented scope includes calibrated classification, fixed-split PhoBERT evidence, evaluated semantic/hybrid retrieval, opt-in cross-encoder re-ranking, and citation-validated RAG orchestration. A 20-case live-provider RAG evaluation was executed, but its 60% provider-error rate does not pass the production-quality gate.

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
.\.venv\Scripts\python -m pip install -r requirements.txt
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

The 16 broad categories overlap. Calibration improves confidence semantics but costs raw macro-F1 and artifact size. Short and out-of-domain inputs may abstain; mojibake and empty inputs are rejected. Streamlit uses the same result-object semantics and never labels an uncalibrated score as probability.

Never commit API keys, raw data, generated outputs, model checkpoints, `.joblib` files, SQLite databases, or personal applicant data.

## Phase 3: verified Colab result

PhoBERT-base was fine-tuned on Colab using the exact Phase 1 fixed split. The received official bundle passed schema, artifact-contract, CRC, SHA-256, split-count, zero-overlap, and prediction-level metric checks.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| PhoBERT-base | 0.6343 | 0.5661 | 0.6318 |
| Phase 1 Logistic Regression | 0.6012 | 0.5623 | 0.6024 |

The official test partition contains 7,623 examples across 16 categories. Checkpoint selection used validation macro-F1; the best checkpoint was epoch 3 / step 5,004 with validation macro-F1 0.5752. The generated model and checkpoints remain outside Git under the artifact policy.

Phase 3 is not yet fully closed: local/Colab inference latency, Transformer calibration or abstention, and dedicated short/OOD robustness evaluation are not present in this run. See `reports/PORTFOLIO_REPORT.md` for the verified evidence and remaining gates.

## Phase 3A: Colab preparation

The Transformer CLI consumes the Phase 1 fixed split manifest directly and validates dataset/manifest SHA-256 fingerprints before model loading. It does not create a new random split. Preparation and the first official PhoBERT run are complete.

Use [the exact Colab runbook](docs/PROJECT_GUIDE.md) and `notebooks/03_colab_transformer_training.ipynb`. Smoke mode uses stratified per-class subsets and a tiny model under an isolated Drive directory; official outputs and resumable checkpoints are written directly to a separate Drive directory.

Local-to-Colab preparation:

```powershell
.\.venv\Scripts\python -m scripts.download_vietjobs --accept-license
.\.venv\Scripts\python -m scripts.phase3_preflight --report outputs/phase3/utf8_preflight_verification.json
```

The dataset downloader pins the Hugging Face revision and verifies the exact Phase 1 SHA-256 before installing the file.

## Phase 4: semantic and hybrid retrieval

The retrieval corpus contains 30,483 unique train+validation records; all 7,623 fixed test records are forbidden from the index. Every result includes a stable `vietjobs:<hash-prefix>` document ID, source job ID, method-specific score, title, category, location, experience, contract type and salary metadata.

| Retriever | Recall@5 | Recall@10 | MRR | NDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.3153 | 0.4101 | **0.7181** | 0.4832 | **16.4** | **165.3** |
| multilingual-e5-small + FAISS | 0.3185 | 0.5161 | 0.6972 | 0.5060 | 74.5 | 204.3 |
| Hybrid RRF | **0.3573** | **0.5312** | 0.6676 | **0.5316** | 142.5 | 390.1 |

Hybrid RRF is the quality choice for top-10 similar-job search, but it is not universally better: BM25 has the best MRR and substantially lower latency. Metrics use evaluation set v1.1 with 12 manually inspected, pooled queries. Corpus fingerprint: `ab01461de280c703f92b026ea0f7200451eb3614f6b7b0633ec364592ed6ad43`; evaluation fingerprint: `187407c72086a0896bfcc2a315e7011090740ef9113bb94c8bedb428827f3740`.

See `docs/PROJECT_GUIDE.md` for architecture and commands, and `reports/PORTFOLIO_REPORT.md` for observed results and limitations.

## Phase 5-6: re-ranking and grounded RAG

Hybrid + cross-encoder improved NDCG@10 from 0.5316 to 0.5462, while MRR
decreased from 0.6676 to 0.6508 and CPU p50 increased from 93.2 ms to
1,379.0 ms. Fast hybrid remains the default; re-ranking is opt-in.

Grounded generation never changes the classifier category. Every factual claim
requires selected stable source IDs and exact evidence quotes. Unknown IDs,
unsupported quotes, prompt-injection instructions, and factual claims in an
insufficient-evidence response are rejected. Eight reviewed contract fixtures
are evaluated separately as fixture-validator checks; their metrics are not a
live-provider quality claim. A separate 20-case sanitized live set and runner
exist, but the current status is not_run_missing_provider_authorization.
LangChain is not implemented or claimed.

## Phase 7: API, UI, Docker, and CI

The FastAPI interface provides `GET /health`, `GET /categories`,
`POST /classify`, `POST /search`, and `POST /explain`. Pydantic validates input;
errors include code/message/request ID; services lazy-load and cache local
artifacts once per process. Health separates service liveness, artifact
availability, loaded state, and model readiness.

The UTF-8 Streamlit app has Classification, Similar Jobs, Category Insights,
Model Evaluation, and Error Analysis tabs. It labels calibrated values
`probability` and all uncalibrated/demo values `score`, never confidence.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:APP_MODE='demo'
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\uvicorn src.api.main:app --host 0.0.0.0 --port 8000
.\.venv\Scripts\streamlit run streamlit_app.py --server.port 8501
```

API documentation is at `http://localhost:8000/docs`. Demo mode uses only the
synthetic sanitized sample and needs no model/API key. Full mode uses ignored
artifacts and environment-only provider configuration; see
`docs/PROJECT_GUIDE.md`.

```powershell
docker build -t vietnamese-job-intelligence:demo .
docker run --rm -p 8000:8000 vietnamese-job-intelligence:demo
```

The digest-pinned Dockerfile demo image built successfully, runs non-root, excludes raw
data/secrets/models, and reached Docker health status healthy. Health,
categories and classify smoke requests passed. Local CI-equivalent commands
pass; remote GitHub Actions is not claimed until a pushed commit has a green run.

## Reproducibility commands

```powershell
python -m scripts.download_vietjobs --accept-license
python -m src.classical_phase2 --config configs/default.yaml --phase2-config configs/classical_phase2.yaml
python -m src.retrieval_cli --config configs/retrieval.yaml build
python -m src.retrieval_cli --config configs/retrieval.yaml evaluate --repeats 5
python -m src.reranking_cli --config configs/reranking.yaml evaluate --repeats 3
python -m scripts.evaluate_rag
python -m scripts.evaluate_live_rag
# Explicit opt-in; may incur provider cost:
python -m scripts.evaluate_live_rag --authorize-live-provider
python -m scripts.generate_phase6_report
python -m scripts.report_reproducibility
python -m scripts.audit_public_repo --include-working-tree
```

The upstream VietJobs metadata did not declare a machine-readable license at
audit time, so raw data is not redistributed. Model/data terms and artifact
mounts are documented in `docs/PROJECT_GUIDE.md`.
The public demo contains no real employer/applicant records.

## Artifact availability

The machine-readable source of truth is configs/artifacts.yaml.

| Artifact group | Committed | Demo | Full | Rebuild/download |
|---|---|---:|---:|---|
| Sanitized sample | yes | required | required | none |
| Classical model | no | no | required | classical Phase 2 command |
| PhoBERT evidence | report only | no | optional | Colab runbook |
| PhoBERT checkpoint/predictions | no | no | optional | external bundle/Colab |
| BM25 + dense/FAISS artifacts | no | no | required | retrieval build |
| Cross-encoder cache | no | no | required | pinned upstream download |
| Fixture validator artifact | no | no | no | scripts.evaluate_rag |
| Live evaluation artifact | status only | no | no | scripts.evaluate_live_rag |

## Product limitations and ethics

- Labels are broad, overlapping, and imbalanced.
- Retrieval evaluation has only 12 reviewed pooled queries.
- Cross-encoder CPU and cold-start latency are high.
- Exact quotes establish traceability, not full semantic entailment.
- Live LLM quality, cost, rate limits, and network latency are unbenchmarked.
- Salary/location/experience text is noisy and is not career advice.
- Never expose applicant PII, private applications, restricted raw data, or keys.
- The system is not deployed, monitored, or production-ready.

The complete architecture, commands, artifact policy, and privacy notes are in `docs/PROJECT_GUIDE.md`; observed metrics and claim gates are in `reports/PORTFOLIO_REPORT.md`. Screenshots are not committed; run deterministic demo mode to inspect the current UI. No repository URL is advertised because public visibility has not been independently verified.
