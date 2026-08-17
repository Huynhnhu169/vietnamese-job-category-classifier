# Vietnamese Job Intelligence System

A reproducible portfolio project for leakage-safe Vietnamese job classification,
semantic/hybrid retrieval, cross-encoder re-ranking, and citation-grounded
career insights. The classifier remains authoritative; retrieval and generation
provide evidence rather than replacing supervised classification.

No public deployment URL is claimed. Run the deterministic demo locally.

## Architecture

```mermaid
flowchart LR
 A[Job text] --> B[Calibrated classifier]
 B --> C[Category + probability/abstention]
 A --> D[BM25 + multilingual-e5]
 D --> E[RRF hybrid]
 E --> F[Cross-encoder]
 F --> G[Bounded evidence]
 C --> H[Grounded insights]
 G --> H
 H --> I[Citation + exact-quote validator]
 I --> J[Structured response or abstention]
```

`demo` mode needs no raw data, model, index, or API key and labels heuristic
outputs as `score`. `full` mode lazy-loads explicitly required artifacts;
calibrated output is `probability`, while uncalibrated output remains `score`.

## Dataset and integrity

Official experiments used 48,092 VietJobs rows and 16 broad categories. Unicode
NFC/whitespace normalization, canonical-text hashing, exact deduplication,
conflict removal, and deterministic hash-group splitting produced 38,106 rows:
26,673 train, 3,810 validation, and 7,623 test. No canonical hash crosses splits.

- Exact duplicate rows removed: 1,139.
- Conflicting hashes: 4,186, covering 9,341 removed rows.
- Dataset SHA-256: `85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477`.
- Split SHA-256: `fee85652fc77ec4723f8e8af90b7aee1da8ef0dfd29bfa9369d4da12845988cd`.
- Random seed: 42.

The upstream dataset metadata did not declare a machine-readable license during
the audit, so the raw CSV is not redistributed. Review
[dataset/model licensing](docs/LICENSES_AND_DATA.md) first. The committed
eight-row demo dataset is manually authored, synthetic, and sanitized.

## Models and observed metrics

| Classifier | Accuracy | Macro F1 | Weighted F1 | Scope |
|---|---:|---:|---:|---|
| Phase 1 Logistic Regression | 0.6012 | 0.5623 | 0.6024 | Fixed test, 7,623 |
| Calibrated LinearSVC deployment | 0.5759 | 0.5039 | 0.5742 | Fixed test, 7,623 |
| PhoBERT-base | **0.6343** | **0.5661** | **0.6318** | Fixed test, 7,623 |

The CPU deployment model is calibrated and supports honest abstention. At
probability threshold 0.40, coverage is 72.90% and accepted-example accuracy is
64.57%. PhoBERT has stronger classification metrics but no completed calibration
or abstention benchmark.

The retrieval corpus has 30,483 unique train+validation records; fixed-test jobs
are excluded. Fingerprint:
`ab01461de280c703f92b026ea0f7200451eb3614f6b7b0633ec364592ed6ad43`.

| Retriever | Recall@5 | Recall@10 | MRR | NDCG@10 | p50 ms |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3153 | 0.4101 | **0.7181** | 0.4832 | **7.6** |
| multilingual-e5 + FAISS | 0.3185 | 0.5161 | 0.6972 | 0.5060 | 40.3 |
| Hybrid RRF | **0.3573** | 0.5312 | 0.6676 | 0.5316 | 93.2 |
| Hybrid + cross-encoder | 0.3567 | **0.5315** | 0.6508 | **0.5462** | 1379.0 |

Re-ranking improves graded ranking but lowers MRR and adds CPU latency, so fast
hybrid is the default and re-ranking is opt-in.

RAG factual claims require stable IDs and exact evidence quotes. Unknown IDs,
unsupported salary claims, missing quotes, and facts in abstention responses are
rejected. Eight reviewed contract fixtures remain validator-only evidence. The
separate 20-case live-provider set has status
`not_run_missing_provider_authorization`; no live quality metric is claimed.
LangChain is not used or claimed.

## Install and run

Python 3.11 is supported.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-demo.txt
$env:APP_MODE='demo'
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\uvicorn src.api.main:app --host 0.0.0.0 --port 8000
.\.venv\Scripts\streamlit run streamlit_app.py --server.port 8501
```

Open `/docs` on port 8000 and Streamlit on port 8501. For full artifacts:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-api.txt
$env:APP_MODE='full'
$env:RAG_API_BASE='https://your-provider.example/v1'
$env:RAG_API_KEY='set-locally-only'
$env:RAG_MODEL='provider-model-name'
.\.venv\Scripts\uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

See [deployment and artifact mounts](docs/DEPLOYMENT.md). `.env` is ignored;
CI and demo mode require no secret.

## API

| Endpoint | Contract |
|---|---|
| `GET /health` | Liveness plus availability/loaded state and model readiness |
| `GET /categories` | Category labels |
| `POST /classify` | Category, probability or score, threshold, abstention |
| `POST /search` | BM25/dense/hybrid and optional separately scored re-ranking |
| `POST /explain` | Citation-validated insights or insufficient evidence |

```powershell
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d '{"text":"Kỹ sư Python backend và SQL"}'
curl.exe -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{"query":"Python backend API","method":"hybrid","top_k":5,"rerank":false}'
curl.exe -X POST http://localhost:8000/explain -H "Content-Type: application/json" -d '{"text":"Kỹ sư Python backend và SQL","question":"Kỹ năng nào được nêu?"}'
```

Pydantic rejects blank/oversized/unknown fields. Errors contain code, message,
and request ID. Provider and service timeouts become structured 502/504 errors.

## Rebuild and evaluate

```powershell
python -m scripts.download_vietjobs --accept-license
python -m src.classical_phase2 --config configs/default.yaml --phase2-config configs/classical_phase2.yaml
# Transformer: follow docs/COLAB_PHASE3A_RUNBOOK.md
python -m src.retrieval_cli --config configs/retrieval.yaml build
python -m src.retrieval_cli --config configs/retrieval.yaml evaluate --repeats 5
python -m src.reranking_cli --config configs/reranking.yaml evaluate --repeats 3
python -m scripts.evaluate_rag
python -m scripts.report_reproducibility
python -m scripts.audit_public_repo --include-working-tree
```

Artifacts record dependency versions, configuration, seed, dataset/split
fingerprints, and run identity. Generated data, models, indexes, checkpoints,
databases, and outputs are ignored.

## Docker and CI

```powershell
docker build -t vietnamese-job-intelligence:demo .
docker run --rm -p 8000:8000 vietnamese-job-intelligence:demo
```

The digest-pinned lightweight image was built and verified non-root. A temporary
container reached Docker health status healthy and passed health, categories and
classify smoke requests. Full ML mode uses `requirements-api.txt` plus read-only
mounted artifacts/Hugging Face cache. The local CI-equivalent checks pass;
remote GitHub Actions remains unverified until a commit is pushed.

## Streamlit

The UTF-8 UI has Classification, Similar Jobs, Category Insights, Model
Evaluation, and Error Analysis tabs. It never presents an uncalibrated score as
probability or confidence. Screenshots are not committed; run demo mode to view
the current UI.

## Limitations, ethics, and privacy

- Labels are broad, overlapping, and imbalanced.
- Retrieval evaluation has only 12 reviewed pooled queries.
- Cross-encoder CPU/cold-start latency is high.
- Exact quotes prove traceability, not complete semantic entailment.
- Live LLM quality, cost, rate limits, and network latency are unbenchmarked.
- Salary/location/experience text is noisy and is not career advice or a guarantee.
- Never expose applicant PII, private applications, raw restricted data, or keys.
- The system is not deployed, monitored, or production-ready.

Detailed evidence is in `reports/` and `docs/`. No repository URL is advertised
because public visibility has not been independently verified.
