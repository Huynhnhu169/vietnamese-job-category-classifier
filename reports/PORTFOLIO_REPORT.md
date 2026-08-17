# Portfolio Results Report

Cập nhật: 2026-08-18. Đây là báo cáo kết quả duy nhất được commit. Generated artifacts chi tiết nằm ngoài Git theo `configs/artifacts.yaml`.

## Data integrity

- Raw: 48,092 rows, 16 categories.
- Sau cleanup: 38,106 unique canonical hashes.
- Split: train 26,673; validation 3,810; test 7,623.
- Duplicate hash và cross-split overlap: 0.
- Split manifest SHA-256: `fee85652fc77ec4723f8e8af90b7aee1da8ef0dfd29bfa9369d4da12845988cd`.
- Loại 1,139 duplicate rows và 9,341 rows thuộc 4,186 conflicting hashes.

## Classification

| Model | Accuracy | Macro F1 | Weighted F1 | Scope |
|---|---:|---:|---:|---|
| Calibrated LinearSVC | 0.5759 | 0.5039 | 0.5742 | Fixed test, 7,623 |
| PhoBERT-base | 0.6343 | 0.5661 | 0.6318 | Fixed test, 7,623 |

Classical calibration: ECE 0.0620, multiclass Brier 0.5545. Threshold 0.40 đạt coverage 72.90%, accepted accuracy 64.57%, accepted macro-F1 0.5492.

PhoBERT official run: `official-20260814T164115Z`, checkpoint epoch 3/step 5,004 được chọn bằng validation macro-F1 0.5752. Dataset và split fingerprints khớp; predictions 7,623 rows tái tạo đúng metrics. Weakest class `nhóm_nghề_khác` có F1 0.0000; confusion lớn tập trung ở tourism–sales, sales–tourism, marketing–design, production–sales. Inference latency, calibration/abstention và qualitative error review chưa hoàn tất.

## Retrieval

Corpus 30,483 train+validation documents; fixed test leakage bằng 0. Evaluation v1.1 có 12 manually reviewed pooled queries.

| Method | Recall@10 | MRR | NDCG@10 | p50 ms |
|---|---:|---:|---:|---:|
| BM25 | 0.4101 | **0.7181** | 0.4832 | **7.6** |
| Dense | 0.5161 | 0.6972 | 0.5060 | 40.3 |
| Hybrid RRF | 0.5312 | 0.6676 | 0.5316 | 93.2 |
| Hybrid + cross-encoder | **0.5315** | 0.6508 | **0.5462** | 1,379.0 |

Hybrid dẫn Recall/NDCG@10; BM25 dẫn MRR/latency. Reranker tăng graded ordering nhưng giảm MRR và có chi phí CPU lớn, nên giữ opt-in. Evaluation set nhỏ nên không suy rộng production.

## Grounded RAG

Fixture validator: 8 cases; guardrail decision accuracy 1.0, citation correctness 1.0, unsupported-claim rate sau validation 0.0, abstention correctness 1.0. Đây chỉ là deterministic fixture metrics.

Live run ngày 2026-08-17 dùng 20 sanitized cases với `openai/gpt-oss-120b`: provider error rate 0.60, abstention correctness 0.50, p50/p95 latency 3,027/6,783 ms. Citation correctness/completeness bằng 1.0 chỉ trên accepted successful outputs; human review chưa hoàn tất. Vì tỷ lệ provider error cao, live RAG quality chưa đạt production gate và không được claim “0% hallucination”. LangChain không được triển khai hoặc claim.

## Productization

- FastAPI endpoints health/categories/classify/search/explain đã smoke-test ở demo mode.
- Streamlit five-tab workflow và AppTest pass.
- Docker demo image chạy non-root, build thành công và đạt health status healthy trong local verification.
- Public audit không phát hiện secret, private data, raw VietJobs hoặc tracked artifact trên 10 MiB.
- Clean-checkout demo verification pass.
- Remote GitHub Actions chỉ được claim sau khi commit/push và workflow xanh.

## Verification gần nhất

- Pytest: 78 passed.
- Ruff: pass.
- Compileall: pass.
- Pip check: pass.
- Public working-tree audit: pass, 128 candidate files trước consolidation.
- Clean-checkout verification: pass, source fingerprint `82e9010164d152eb15cee736a0beec5ff7280b707cc668fce4e19bbd07f31a0c` trước consolidation; phải sinh lại sau cleanup.

## Supported claims

- Leakage-safe Vietnamese classification trên 38,106 cleaned postings và 16 categories.
- Calibrated classical classification với ECE/Brier và abstention.
- Fixed-split PhoBERT-base đạt 63.43% accuracy và 56.61% macro-F1.
- BM25, multilingual-e5/FAISS, hybrid RRF và cross-encoder reranking với measured trade-offs.
- FastAPI, Streamlit và cited grounded-response guardrails.

## Không được claim

- Production-ready hoặc fully reproducible full mode từ clean clone.
- Live RAG có 0% hallucination hoặc production faithfulness.
- Hybrid/reranking tốt hơn trên mọi metric.
- Dataset VietJobs là open-source/redistributable.
- Remote CI verified trước khi GitHub Actions chạy xanh.