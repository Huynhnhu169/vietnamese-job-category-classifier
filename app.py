from __future__ import annotations
import json
import pandas as pd
import streamlit as st
from src.load_data import load_jobs
from src.predict import predict_classical, predict_transformer
from src.utils import load_config, project_path

st.set_page_config(page_title="Vietnamese Job Category Classifier", page_icon="💼", layout="wide")
st.title("Vietnamese Job Category Classifier")
st.caption("Classical ML baselines and PhoBERT/XLM-R fine-tuning for Vietnamese job text")
model_type = st.selectbox("Model", ["classical", "transformer"], format_func=lambda x: "Classical baseline" if x == "classical" else "Transformer")
config = load_config("configs/default.yaml" if model_type == "classical" else "configs/transformer.yaml")
jobs, using_sample, source = load_jobs(config, transformer_text=model_type == "transformer")
st.header("Dataset overview"); st.write(f"`{source}` — {len(jobs):,} rows, {jobs.category.nunique()} categories")
st.bar_chart(jobs.category.value_counts())
metrics_path = project_path("outputs/evaluation/classical_metrics.json" if model_type == "classical" else config["outputs"]["metrics_path"])
st.header("Model performance")
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")); a,b,c=st.columns(3)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}"); b.metric("Macro F1", f"{metrics['macro_f1']:.3f}"); c.metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")
else: st.info(f"No {model_type} metrics/model found. Train it first.")
comparison = project_path("outputs/evaluation/model_comparison.csv")
if comparison.exists(): st.header("Classical comparison"); st.dataframe(pd.read_csv(comparison), use_container_width=True)
st.header("Try a prediction")
text = st.text_area("Vietnamese job title or description", "Tuyển thực tập sinh AI biết Python và SQL")
if st.button("Predict"):
    try:
        result = predict_classical(text) if model_type == "classical" else predict_transformer(text, config)
        st.success(f"{result[0][0]} — {result[0][1]:.1%}"); st.dataframe(pd.DataFrame(result, columns=["Category", "Confidence"]), use_container_width=True)
    except (FileNotFoundError, ImportError) as error: st.error(str(error))
st.header("Limitations")
st.write("Metrics are generated only after local/Colab runs. Checkpoints and raw data are excluded from GitHub.")
