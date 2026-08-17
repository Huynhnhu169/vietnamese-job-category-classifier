# Project Guide

Tài liệu duy nhất cho Vietnamese Job Intelligence System. README ở root cung cấp quickstart; file này chứa hướng dẫn dữ liệu, huấn luyện, retrieval, RAG và deployment.

## Chế độ chạy

### Demo

Demo là chế độ mặc định, dùng `data/sample/demo_jobs.csv`, không cần API key, raw VietJobs, model lớn hay index ngoài Git.

```powershell
$env:APP_MODE='demo'
.\.venv\Scripts\uvicorn src.api.main:app --host 0.0.0.0 --port 8000
.\.venv\Scripts\streamlit run streamlit_app.py --server.port 8501
```

### Full

Đặt `APP_MODE=full` và cung cấp artifact trong `configs/artifacts.yaml`. Full mode không âm thầm fallback sang demo. Các artifact chính gồm classical model, PhoBERT bundle bên ngoài, retrieval corpus, BM25, FAISS/dense embedding và model cache. Với `/explain`, đặt `RAG_API_BASE`, `RAG_API_KEY`, `RAG_MODEL` qua environment; không commit `.env`.

## Dữ liệu và giấy phép

- Source code: MIT.
- `data/sample/demo_jobs.csv`: dữ liệu synthetic, không chứa employer/applicant/contact thật.
- VietJobs: revision `ea140511b77935704e93d21c2973b72f46d48902`, SHA-256 `85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477`.
- Metadata upstream chưa công bố machine-readable license tại thời điểm audit 2026-08-17. Không redistribute CSV; người dùng phải tự xem điều khoản và chấp nhận rõ ràng.

```powershell
.\.venv\Scripts\python -m scripts.download_vietjobs --accept-license
.\.venv\Scripts\python -m scripts.phase3_preflight --report outputs/phase3/utf8_preflight_verification.json
```

Model upstream: `vinai/phobert-base` (MIT), `intfloat/multilingual-e5-small` (MIT), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0). Model weights không được commit.

## Phase 3: PhoBERT

Notebook được giữ tại `notebooks/03_colab_transformer_training.ipynb`. Chọn GPU, clone/upload repository, cài `requirements.txt`, tải dataset đã pin revision, cung cấp fixed split manifest và chạy smoke trước official training. Output official phải ở Drive, có metadata, metrics, predictions, confusion matrix, tokenizer/model, manifest và artifact hashes. Không chạy cell resume sau một run đã hoàn tất.

PhoBERT yêu cầu Vietnamese word segmentation; thí nghiệm accuracy tiếp theo phải so sánh baseline raw với VnCoreNLP segmentation trên cùng fixed split.

## Phase 4: retrieval

Corpus chỉ dùng train + validation (30,483 record), cấm fixed test. Stable ID dựa trên canonical text hash. Hệ thống gồm BM25, multilingual-e5/FAISS và hybrid RRF, kèm category/location/experience/contract filters.

```powershell
python -m src.retrieval_cli --config configs/retrieval.yaml build --skip-dense
python -m src.retrieval_cli --config configs/retrieval.yaml build-dense
python -m src.retrieval_cli --config configs/retrieval.yaml evaluate --repeats 5
python -m src.retrieval_cli search "kỹ sư AI Python" --method hybrid --top-k 5
```

## Phase 5: reranking

Cross-encoder rerank top-20 hybrid candidates và trả top-5. Reranker là opt-in vì tăng NDCG nhưng chậm hơn đáng kể và có thể giảm MRR.

```powershell
python -m src.reranking_cli --config configs/reranking.yaml search "kỹ sư Python backend" --top-k 5
python -m src.reranking_cli --config configs/reranking.yaml evaluate --repeats 3
```

## Phase 6: grounded RAG

RAG tách provider, prompt schema, citation validation và abstention. Factual claim phải trỏ tới retrieved stable ID; recommendation phải được đánh dấu; thiếu evidence phải abstain. Fixture evaluation không được gọi là live quality.

```powershell
python -m scripts.evaluate_rag
python -m scripts.evaluate_live_rag
# Chỉ khi đã được phép gọi provider có thể phát sinh chi phí:
python -m scripts.evaluate_live_rag --authorize-live-provider
```

Live artifact mặc định nằm ở `data/evaluation/phase6_live_evaluation_status.json`; generated reports mới phải ghi dưới `outputs/`.

## API

- `GET /health`
- `GET /categories`
- `POST /classify`
- `POST /search`
- `POST /explain`

## Docker

```powershell
docker build -t vietnamese-job-intelligence:demo .
docker run --rm -p 8000:8000 vietnamese-job-intelligence:demo
```

Image demo chạy non-root, không chứa raw data, outputs, `.env`, checkpoint hoặc model cache. Full mode cần image/dependency layer riêng và artifact mounts read-only.

## Kiểm tra trước commit

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m compileall -q src tests scripts streamlit_app.py
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m scripts.audit_public_repo --include-working-tree
.\.venv\Scripts\python -m scripts.verify_clean_checkout --output outputs/audits/clean_checkout_verification.json
```

## Chính sách artifact

Raw/processed data, outputs, `.env`, model/checkpoint, embedding/index và cache bị loại khỏi Git/Docker. `configs/artifacts.yaml` là source of truth về artifact committed, external hoặc cần rebuild.