# Results

## Status

The current run used `data/raw/VietJobs/VietJobs.csv`: 48,092 rows after cleaning and 16 categories. No Transformer metric is claimed before Colab training completes.

## Classical baselines

`python -m src.train_classical --config configs/default.yaml` compared five models. The best macro-F1 baseline was **TF-IDF word+character + Logistic Regression**:

- Accuracy: 0.546
- Macro F1: 0.524
- Weighted F1: 0.543

The observed comparison, classification report, and confusion matrix are in `outputs/evaluation/`.

## Transformer

Run `python -m src.train_transformer --config configs/transformer.yaml` on a Colab T4 GPU. The script exports actual test metrics, predictions, label mapping, and a confusion matrix. **Transformer training has not yet run, so there are no Transformer results to report.** It reports whether accuracy reaches 0.80 only after evaluation.

## Limitations

Job categories can overlap and may be imbalanced. Results should be compared using the same fixed split and reported with macro F1 as well as accuracy.
