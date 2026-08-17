# Phase 0–2 audit

Audit date: 2026-08-14. Checked against the staged upgrade plan.

## Phase 0 — safe baseline

- PASS: Python 3.11 and runtime/test dependencies are pinned.
- PASS: legacy pre-cleanup metrics are separated from corrected results.
- PASS: sanitized sample data exists; generated/raw artifacts are ignored.
- PASS: classical training and inference are reproducible in the pinned environment.

## Phase 1 — data integrity

- PASS: Unicode NFC normalization, canonical text and SHA-256 hashing exist.
- PASS: 1,139 redundant duplicate text-label rows are removed and reported.
- PASS: 4,186 conflicting hashes covering 9,341 rows are removed under the documented policy.
- PASS: fixed manifest has 38,106 unique hashes: train 26,673, validation 3,810, test 7,623.
- PASS: every hash belongs to exactly one split; cross-split overlap is zero.

## Phase 2 — modeling and confidence

- PASS: five field ablations use the fixed split.
- PASS: six required model families and two bounded TF-IDF configurations were compared.
- PASS: model/input/threshold selection used validation, not test.
- PASS: calibration, Brier, ECE, latency, artifact size and confusion matrix are generated.
- PASS: calibrated outputs use probability; uncalibrated outputs use score.
- PASS: threshold 0.40 and abstention coverage are evaluated.
- PASS: empty, short, out-of-domain and mojibake inputs are tested.

Observed selected classical result: Calibrated LinearSVC, test accuracy 0.5759, macro-F1 0.5039, weighted-F1 0.5742, ECE 0.0620. Logistic Regression remains stronger in raw macro-F1 but is not presented as calibrated confidence.

## Subsequent verified milestone

An official fixed-split PhoBERT-base run was completed on Colab after this Phase 0-2 audit. Its received artifact bundle and predictions were independently validated; see `reports/phase3_transformer_results.md`. Semantic retrieval, RAG and re-ranking remain incomplete and are not claimed.
