# Phase 3 Transformer result audit

Audit date: 2026-08-15. The executed notebook and official Colab artifact bundle were treated as evidence, not as instructions.

## Run identity and integrity

- Run ID: `official-20260814T164115Z`; status: `completed`.
- Model: `vinai/phobert-base`; four configured epochs; seed 42.
- Source commit: `7378a03ed7150e4c368819ae1c2727ead2ee1962`.
- Dataset SHA-256: `85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477`.
- Split-manifest SHA-256: `fee85652fc77ec4723f8e8af90b7aee1da8ef0dfd29bfa9369d4da12845988cd`.
- Split counts: train 26,673; validation 3,810; test 7,623.
- Canonical-text hash overlap: train/validation 0; train/test 0; validation/test 0.
- Received ZIP SHA-256: `f5b2ebe29482f371bf049ba6450d9f7fccc76d55fe724561c1b0eea3ebccabf9`.
- ZIP CRC, metadata schema, required artifact contract, and every hash in `artifact_manifest.json`: PASS.
- The bundle contains no raw VietJobs CSV. Generated models and checkpoints remain excluded from Git.

The submitted metadata schema is byte-identical to `schemas/transformer_run_metadata.schema.json` (SHA-256 `af8ef63857ee742405100da7cf9bf473cce6b84d438f986e1369db40ca450b2f`).

## Selection and test result

Checkpoint selection used validation macro-F1. Epoch 3 / step 5,004 achieved the best validation macro-F1, 0.575174; epoch 4 / step 6,672 achieved 0.574272. The exported `model/model.safetensors` hash matches the selected checkpoint-5004 model.

| Evaluation | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Validation, selected checkpoint | 0.6417 | 0.5752 | 0.6391 |
| Official fixed test | 0.6343 | 0.5661 | 0.6318 |

All test metrics were recomputed from the 7,623-row prediction CSV and match `transformer_metrics.json` exactly. The model artifact is 540,066,448 bytes (about 515 MiB). Metadata timestamps span 31 minutes 36.7 seconds, but this is wall-clock run duration and is not reported as pure training time.

Relative to the corrected Phase 1 Logistic Regression test, PhoBERT improves accuracy by 0.0331 and weighted F1 by 0.0294, while macro-F1 improves by 0.0038. This is a measured comparison on the same fixed test split.

## Per-class observations

The strongest class F1 is finance/accounting/banking/insurance at 0.8592. The weakest is `nhóm_nghề_khác` at 0.0000 (62 test examples); agriculture/energy/environment reaches 0.3678 and electrical/electronics/telecommunications reaches 0.4032. Rare and semantically broad categories remain difficult.

The largest directed confusion counts are:

| Actual | Predicted | Count |
|---|---|---:|
| Tourism/restaurant/hotel/service | Sales/customer service | 142 |
| Sales/customer service | Tourism/restaurant/hotel/service | 138 |
| Marketing/media/advertising/content | Design/art/entertainment/media | 103 |
| Production/general labor/mechanics | Sales/customer service | 101 |
| Marketing/media/advertising/content | Sales/customer service | 91 |

## Phase 3 gates

- PASS: official PhoBERT fine-tuning completed with a full model artifact.
- PASS: exact Phase 1 dataset and fixed split fingerprints validated before training.
- PASS: model selection used validation; test metrics were produced after selection.
- PASS: accuracy, macro-F1, weighted-F1, per-class report, confusion matrix and test predictions exist.
- PASS: artifact contract, run metadata, dependency versions and resumable checkpoints exist.
- PARTIAL: error analysis records major confusion pairs, but no qualitative sample review has been performed.
- FAIL: inference latency was not measured in the received run.
- FAIL: Transformer confidence calibration and abstention were not evaluated.
- FAIL: dedicated title-only, short, empty, out-of-domain and mojibake Transformer checks were not exported.

Therefore the evidence supports a fixed-split PhoBERT fine-tuning and benchmark claim, but not a claim that all Phase 3 robustness, latency, or uncertainty work is complete. No semantic retrieval, RAG, or re-ranking claim is supported.

## Supported CV claim

Fine-tuned PhoBERT-base for 16-category Vietnamese job classification on a duplicate-aware fixed split of 38,106 cleaned postings, achieving 63.43% accuracy and 56.61% macro-F1 on 7,623 held-out examples, with reproducible fingerprints and artifact validation.
