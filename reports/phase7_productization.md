# Phase 7 productization verification

Audit date: 2026-08-17. Runtime: CPython 3.11.7 on Windows.

## Verification

- Full local suite after Phase 6-7 remediation: 76 passed without warnings.
- Clean virtualenv with `requirements-ci.txt`: 64 passed, one optional FAISS test
  skipped because the lightweight CI environment intentionally excludes FAISS,
  Torch, Transformers and sentence-transformers.
- Ruff configured fatal-error checks: PASS.
- Public repository audit including untracked candidate files: PASS, 112 files.
- Dependency audit after upgrading FastAPI to 0.141.1 and Starlette to 1.6.0:
  no known vulnerabilities found. The previous Starlette 0.47.3 pin was rejected
  after pip-audit reported six advisories.
- FastAPI live HTTP smoke: health, categories, classify, search and explain PASS.
- Streamlit process health: HTTP 200/`ok`; AppTest classification, search and
  insights workflows PASS; five-tab layout PASS.
- Docker CLI/Engine 29.6.2: image `vietnamese-job-intelligence:demo` built
  successfully from the digest-pinned Python 3.11.9 slim base. The container
  reached Docker health status `healthy`; health, categories and classify
  smoke requests passed, then the temporary container was stopped and removed.

## API smoke result

| Endpoint | Status/evidence |
|---|---|
| `GET /health` | `ok`, service healthy, model ready in demo mode |
| `GET /categories` | 6 sanitized demo categories |
| `POST /classify` | category returned, value label `score`, not probability |
| `POST /search` | 3 traceable demo stable IDs returned |
| `POST /explain` | grounded response with one citation, no abstention |

## Safety

No secret/private-key pattern, `.env`, raw/processed VietJobs data, generated
model, index, checkpoint, private CV/application path, or tracked file above 10
MiB was found in the candidate public file set. `.dockerignore` excludes these
classes and Docker runs as a non-root user. The public demo dataset is synthetic,
UTF-8, and contains no contact data.

## Remaining gates

Remote GitHub Actions has not run because no commit/push was requested. Full
mode requires ignored artifacts and pinned upstream model downloads. Live
provider RAG quality/network/cost remains unevaluated because no authorized
provider call was made. Clean-environment verification is recorded in
`reports/clean_checkout_verification.json`. No public deployment URL is claimed.
