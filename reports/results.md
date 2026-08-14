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

Calibration and abstention improve output honesty but reduce raw test macro-F1 relative to Logistic Regression. The broad taxonomy remains overlapping, and rare classes remain difficult. Transformer training, semantic retrieval, RAG, and re-ranking are not complete.

## Phase 3A status

Colab preparation is implemented and locally tested. The Transformer pipeline validates the fixed split manifest and dataset fingerprints, asserts zero hash overlap, isolates smoke outputs, supports checkpoint resume, writes run metadata, and exports an artifact manifest. Full Transformer training has not run, so there are no PhoBERT metrics or fine-tuning claims.
