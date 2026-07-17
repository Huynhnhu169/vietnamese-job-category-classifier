# Vietnamese Job Category Classifier

Portfolio-ready Vietnamese job-category classification using the public VietJobs dataset. The repository keeps transparent classical baselines and adds Transformer fine-tuning on Google Colab T4 for the high-accuracy model.

## Models

- Baselines: DummyClassifier, TF-IDF + Logistic Regression, TF-IDF word/character + LinearSVC, SGDClassifier, and ComplementNB.
- High-accuracy path: fine-tune `vinai/phobert-base`; `xlm-roberta-base` is a fallback. Logistic Regression is now a baseline only.

## Dataset

Use VietJobs from [VinNLP/VietJobs](https://github.com/VinNLP/VietJobs) / Hugging Face `dinhieufam/VietJobs`. Place it at `data/raw/VietJobs/VietJobs.csv`. The raw data, checkpoints, generated outputs and model files are excluded from GitHub.

## Local classical training

```powershell
pip install -r requirements.txt
python -m src.train_classical --config configs/default.yaml
python -m src.evaluate --config configs/default.yaml --model-type classical
python -m src.predict --config configs/default.yaml --model-type classical --text "Tuyển thực tập sinh AI biết Python và SQL"
python -m streamlit run app.py
```

## Training on Google Colab

1. Open `notebooks/03_colab_transformer_training.ipynb`.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells.
4. The notebook loads/downloads VietJobs after you place or obtain the approved CSV.
5. The trained model is saved to Google Drive.
6. Metrics are exported to `outputs/evaluation/`.

The equivalent command is:

```bash
python -m src.train_transformer --config configs/transformer.yaml
python -m src.evaluate --config configs/transformer.yaml --model-type transformer
python -m src.predict --config configs/transformer.yaml --model-type transformer --text "Tuyển thực tập sinh AI biết Python và SQL"
```

## Method

The loader maps VietJobs fields into title, description, skills, requirements, benefits, and experience; removes missing labels/empty text/duplicate text-label rows; and filters rare classes. Classical models use word + character TF-IDF. Transformer inputs are cleaned conservatively; Vietnamese word segmentation is configurable for PhoBERT.

## Results

No Transformer metric is claimed until Colab training completes. Generated metrics, classification reports, confusion matrices, predictions, and the model comparison table are written under `outputs/evaluation/`. `reports/results.md` should only report observed values.

## Limitations and future work

Performance depends on label overlap and source-data quality. Compare PhoBERT and XLM-R using the same split, tune max length/batch size/learning rate, and report accuracy plus macro F1—do not claim an 0.80 result without the generated metrics.

## Git safety

Never commit `data/raw/`, `outputs/`, model checkpoints (`.pt`, `.bin`, `.safetensors`), `.joblib`, SQLite files, or virtual environments.
