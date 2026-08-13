# Results

## Corrected leakage-safe baseline

Run: `python -m src.train_classical --config configs/default.yaml`

Dataset audit:

- Input rows: 48,092
- Redundant exact text-label duplicates removed: 1,139
- Conflicting canonical hashes: 4,186
- Rows removed by the documented conflict policy: 9,341
- Final benchmark rows: 38,106
- Split sizes: train 26,673; validation 3,810; test 7,623
- Cross-split canonical-hash overlap: 0

Observed model comparison:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.6012 | 0.5623 |
| TF-IDF + ComplementNB | 0.5994 | 0.4894 |
| TF-IDF + SGDClassifier | 0.5859 | 0.5426 |
| TF-IDF word/character + LinearSVC | 0.5557 | 0.5114 |
| DummyClassifier | 0.1589 | 0.0171 |

The selected Logistic Regression model achieved weighted F1 0.6024 over 16 categories.

## Legacy comparison

The pre-cleanup result was accuracy 0.5459, macro F1 0.5244, and weighted F1 0.5430. It used a random split that was not protected by canonical-text groups, so it is retained only as historical context and is not the primary result.

## Transformer status

The PhoBERT/XLM-R fine-tuning pipeline is implemented, but Transformer training has not been completed on the corrected split. No Transformer performance claim is made.

## Limitations

Category overlap remains a source-label limitation. Classical probability calibration, abstention thresholds, field ablation, and short-title evaluation belong to Phase 2.
