from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.load_data import load_jobs
from src.predict import classify_classical, predict_transformer
from src.utils import load_config, project_path

st.set_page_config(page_title="Vietnamese Job Category Classifier", page_icon="💼", layout="wide")
st.title("Vietnamese Job Category Classifier")
st.caption("Leakage-safe classical NLP with calibrated uncertainty; Transformer training is not yet completed")
model_type = st.selectbox("Model", ["classical", "transformer"], format_func=lambda value: "Calibrated classical model" if value == "classical" else "Transformer pipeline")
config = load_config("configs/default.yaml" if model_type == "classical" else "configs/transformer.yaml")
jobs, using_sample, source = load_jobs(config, transformer_text=model_type == "transformer")
st.header("Dataset overview")
st.write(f"`{source}` — {len(jobs):,} rows, {jobs.category.nunique()} categories")
st.bar_chart(jobs.category.value_counts())

metrics_path = project_path("outputs/evaluation/phase2/phase2_summary.json" if model_type == "classical" else config["outputs"]["metrics_path"])
st.header("Model performance")
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    accuracy, macro, weighted = st.columns(3)
    accuracy.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    macro.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    weighted.metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")
else:
    st.info(f"No {model_type} metrics/model found. Train it first.")

comparison = project_path("outputs/evaluation/phase2/model_comparison_validation.csv")
if comparison.exists() and model_type == "classical":
    st.header("Classical validation comparison")
    st.dataframe(pd.read_csv(comparison), use_container_width=True)

st.header("Try a prediction")
text = st.text_area("Vietnamese job title or description", "Tuyển thực tập sinh AI biết Python, SQL và xử lý ngôn ngữ tự nhiên")
if st.button("Predict"):
    try:
        if model_type == "classical":
            result = classify_classical(text)
            if result.abstained:
                st.warning(result.message)
            else:
                st.success(f"{result.predicted_category} — {result.top_predictions[0][1]:.1%} confidence")
            st.dataframe(pd.DataFrame(result.top_predictions, columns=["Category", "Probability"]), use_container_width=True)
            st.caption(f"Abstention threshold: {result.threshold:.2f}" if result.threshold is not None else "Uncalibrated output: scores only")
        else:
            predictions = predict_transformer(text, config)
            st.success(f"{predictions[0][0]} — {predictions[0][1]:.1%}")
            st.dataframe(pd.DataFrame(predictions, columns=["Category", "Probability"]), use_container_width=True)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        st.error(str(error))

st.header("Limitations")
st.write("Broad categories overlap. Short and out-of-domain inputs may be rejected. Transformer, retrieval, RAG, and re-ranking are not completed.")
