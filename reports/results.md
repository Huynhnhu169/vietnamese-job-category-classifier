# Results

## Phase 2 selection protocol

The fixed training partition was used for fitting candidates and the fixed validation partition for selecting TF-IDF configuration, model, input fields, and abstention threshold. The test partition was evaluated only after selection.

### Validation model comparison

Balanced word/character TF-IDF results:

| Model | Accuracy | Macro F1 | Weighted F1 | ECE | Output |
|---|---:|---:|---:|---:|---|
| Logistic Regression | 0.6092 | 0.5777 | 0.6091 | 0.0546* | score |
| SGDClassifier | 0.5892 | 0.5545 | 0.5875 | 0.0638* | score |
| Calibrated LinearSVC | 0.5906 | 0.5396 | 0.5881 | 0.0680 | probability |
| LinearSVC | 0.5627 | 0.5353 | 0.5589 | N/A | score |
| ComplementNB | 0.6029 | 0.5102 | 0.5784 | 0.1560* | score |
| DummyClassifier | 0.1588 | 0.0171 | 0.0435 | 0.8412* | score |

`*` Diagnostic values from available `predict_proba`; these candidates were not explicitly calibrated and are not exposed as probability/confidence.

### Validation field ablation

| Input | Fields | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Full configured text | title, description, skills, requirements, experience | 0.5906 | 0.5396 | 0.5881 |
| Title only | title | 0.6037 | 0.5386 | 0.6022 |
| Title + technical skills | title, technical_skills | 0.5963 | 0.5314 | 0.5940 |
| Title + skills + requirements | title, skills, requirements | 0.5840 | 0.5297 | 0.5800 |
| Description only | description | 0.5554 | 0.4905 | 0.5513 |

Full configured text won by validation macro-F1.

### Final selected test result

- Model: Calibrated LinearSVC with 3-fold sigmoid calibration on training data.
- TF-IDF: `word_char_balanced`.
- Fields: full configured text.
- Accuracy: 0.5759.
- Macro F1: 0.5039.
- Weighted F1: 0.5742.
- Multiclass Brier score: 0.5545.
- Expected Calibration Error: 0.0620.
- Median inference latency: 2.36 ms/sample.
- Training time: 190.1 seconds.
- Estimated artifact size: 20.48 MB.

Threshold 0.40 was selected on validation. Test coverage is 72.90% (5,557/7,623), accepted-example accuracy is 0.6457, and accepted-example macro-F1 is 0.5492.

Observed edge cases: a full AI description was classified as IT at probability 0.4153; title-only, `AI`, and an out-of-domain cooking sentence abstained; empty and mojibake inputs were rejected.

## Earlier results

- Phase 1 corrected Logistic Regression test: accuracy 0.6012, macro F1 0.5623, weighted F1 0.6024.
- Legacy pre-cleanup result: accuracy 0.5459, macro F1 0.5244, weighted F1 0.5430. It is historical only because its random split was not protected by canonical-text groups.

## Limitations

Calibration and abstention improve classical-model output honesty but reduce raw test macro-F1 relative to Logistic Regression. The broad taxonomy remains overlapping, and rare classes remain difficult. Later sections and dedicated Phase 4-6 reports describe implemented retrieval, re-ranking, and conditional live-provider RAG verification.

## Phase 3 verified Transformer result

The official Colab bundle records a completed `vinai/phobert-base` run on the same corrected fixed split used by the classical benchmarks. The received predictions independently reproduce the reported test metrics:

| Model | Accuracy | Macro F1 | Weighted F1 | Test rows |
|---|---:|---:|---:|---:|
| PhoBERT-base | 0.6343 | 0.5661 | 0.6318 | 7,623 |
| Phase 1 Logistic Regression | 0.6012 | 0.5623 | 0.6024 | 7,623 |
| Phase 2 calibrated deployment model | 0.5759 | 0.5039 | 0.5742 | 7,623 |

Model selection used validation macro-F1. Epoch 3 / step 5,004 was selected with validation macro-F1 0.5752; epoch 4 was lower at 0.5743. The final model artifact is 540,066,448 bytes. The bundle does not contain measured inference latency, Transformer calibration/abstention, or dedicated robustness cases, so those remain Phase 3 gates rather than inferred results.

Full evidence, per-class observations, bundle hashes, and integrity checks are recorded in `reports/phase3_transformer_results.md`.

## Phase 4 retrieval benchmark

All methods use the same 30,483-document train+validation corpus and evaluation v1.1. The fixed test split is excluded from the corpus.

| Retriever | Recall@1 | Recall@5 | Recall@10 | Hit@5 | MRR | NDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.0833 | 0.3153 | 0.4101 | 1.0000 | **0.7181** | 0.4832 | **16.4** | **165.3** |
| Dense E5 | **0.0903** | 0.3185 | 0.5161 | 0.7500 | 0.6972 | 0.5060 | 74.5 | 204.3 |
| Hybrid RRF | 0.0863 | **0.3573** | **0.5312** | 0.9167 | 0.6676 | **0.5316** | 142.5 | 390.1 |

Hybrid RRF (rrf_k=60, candidate depth 100) is selected for top-10 retrieval quality. BM25 remains the recommended low-latency option and leads MRR, so hybrid is not claimed to dominate every objective. The small pooled evaluation set and incomplete exhaustive relevance judgments limit metric precision. Re-ranking and RAG results are reported separately in the Phase 5 and generated Phase 6 reports.
