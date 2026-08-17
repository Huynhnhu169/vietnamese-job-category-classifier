# Deployment and artifact strategy

## Demo mode

Demo mode is the default for Docker and CI. It uses the sanitized eight-row
sample, deterministic keyword classification, token-overlap search, and an
extractive cited explanation. Demo scores are explicitly labeled `score`, never
probability or confidence. No model download or API key is required.

```powershell
$env:APP_MODE='demo'
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
streamlit run streamlit_app.py --server.port 8501
```

## Full artifact mode

Set `APP_MODE=full` and provide every required artifact listed in
`configs/artifacts.yaml`. Missing artifacts are reported explicitly; full mode
does not silently fall back to demo.

- `outputs/models/phase2_selected_classical.joblib`
- `outputs/retrieval/corpus.csv` and corpus metadata
- BM25 NPZ/metadata
- FAISS index, embedding matrix, vector mapping, and dense metadata
- Hugging Face cache access for multilingual-e5 and the cross-encoder

For `/explain`, also set `RAG_API_BASE`, `RAG_API_KEY`, and `RAG_MODEL` in the
environment. Do not bake them into images or commit `.env`.

## Docker

The supplied image is intentionally a lightweight demo image and runs as a
non-root user:

```powershell
docker build -t vietnamese-job-intelligence:demo .
docker run --rm -p 8000:8000 vietnamese-job-intelligence:demo
docker inspect --format='{{json .State.Health}}' vietnamese-job-intelligence:demo
```

Production/full ML mode needs a separate image layer containing
`requirements-api.txt`, plus read-only artifact and Hugging Face cache mounts.
Large model/index files must come from a versioned artifact store; they must not
be copied into Git or the public Docker build context.

At the final Phase 7 verification, Docker CLI/Engine 29.6.2 built the digest-
pinned demo image. A temporary container reached health status healthy; health,
categories and classify smoke requests passed before the container was stopped
and removed.
