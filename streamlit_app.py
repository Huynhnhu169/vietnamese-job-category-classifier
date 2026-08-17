from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.api.schemas import SearchFiltersRequest, SearchRequest
from src.api.services import ServiceRegistry
from src.utils import project_path
from src.artifacts import readiness

st.set_page_config(page_title="Vietnamese Job Intelligence", page_icon="💼", layout="wide")
st.title("Vietnamese Job Intelligence")
st.caption("Classification remains authoritative; retrieval and grounded generation provide traceable supporting evidence.")
state = readiness('demo' if os.getenv('APP_MODE', 'demo') == 'demo' else 'full')
if not state['ready']:
    st.warning('Full mode is not ready. Missing artifacts: ' + ', '.join(item['id'] for item in state['artifacts'] if not item['available']))


@st.cache_resource
def services(): return ServiceRegistry()


def show_prediction(result):
    if result.abstained: st.warning(result.message)
    else: st.success(f"Predicted category: {result.predicted_category}")
    label = "Probability" if result.is_probability else "Score (not a probability)"
    frame = pd.DataFrame(result.top_predictions, columns=["Category", label])
    if result.is_probability: frame[label] = frame[label].map(lambda value: f"{value:.2%}")
    st.dataframe(frame, use_container_width=True, hide_index=True)
    if result.threshold is not None: st.caption(f"Abstention probability threshold: {result.threshold:.2f}")


classification_tab, search_tab, insights_tab, evaluation_tab, errors_tab = st.tabs(["Classification", "Similar Jobs", "Category Insights", "Model Evaluation", "Error Analysis"])

with classification_tab:
    st.subheader("Vietnamese job-category classification")
    text = st.text_area("Job title or description", "Kỹ sư Python backend, xây dựng REST API và làm việc với SQL", key="classification_text")
    if st.button("Classify", key="classify_button"):
        try: show_prediction(services().classify(text))
        except (FileNotFoundError, RuntimeError, ValueError) as exc: st.error(str(exc))
    st.caption(f"Mode: {services().mode}. Demo mode returns heuristic scores, never probabilities.")

with search_tab:
    st.subheader("Similar jobs")
    query = st.text_input("Search query", "Python backend API", key="search_query")
    method = st.selectbox("Retriever", ["hybrid", "bm25", "dense"], disabled=services().mode == "demo")
    rerank = st.checkbox("Enable cross-encoder re-ranking", value=False, disabled=services().mode == "demo")
    top_k = st.slider("Top K", 1, 10, 5)
    location = st.text_input("Location filter", key="location_filter")
    if st.button("Search", key="search_button"):
        try:
            request = SearchRequest(query=query, method=method, top_k=top_k, rerank=rerank, filters=SearchFiltersRequest(location=location or None))
            raw = services().search(request); results, response = (raw, None) if services().mode == "demo" else raw
            st.caption("Retrieval scores are method-specific. Cross-encoder scores, when present, use a separate non-comparable scale.")
            st.dataframe(pd.DataFrame(results).drop(columns=["text", "skills"], errors="ignore"), use_container_width=True, hide_index=True)
            if response: st.caption(f"Retrieval {response.retrieval_latency_ms:.1f} ms | re-ranking {response.reranking_latency_ms:.1f} ms | total {response.total_latency_ms:.1f} ms")
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc: st.error(str(exc))

with insights_tab:
    st.subheader("Grounded category insights")
    insight_text = st.text_area("Job text", "Kỹ sư Python backend, REST API và SQL", key="insight_text")
    question = st.text_input("Optional question about retrieved jobs", key="insight_question")
    if st.button("Generate grounded insights", key="insight_button"):
        try:
            result = services().explain(insight_text, question or None); st.session_state["insight_result"] = result
            if result["insufficient_evidence"]: st.warning(f"Insufficient evidence: {result['warning']}")
            else:
                st.success(f"Classifier category: {result['predicted_category']}")
                for section in ("explanation", "common_skills", "experience_summary"):
                    if result[section]: st.markdown(f"#### {section.replace('_', ' ').title()}")
                    for claim in result[section]:
                        st.markdown(f"- {claim['text']}"); st.caption("Sources: " + ", ".join(claim["source_ids"]))
            latency = result["latency_breakdown"]; st.caption(" | ".join(f"{name}: {value:.1f} ms" for name, value in latency.items()))
            with st.expander("Retrieved evidence", expanded=False): st.dataframe(pd.DataFrame(result["evidence"]), use_container_width=True)
        except Exception as exc: st.error(str(exc))

with evaluation_tab:
    st.subheader("Observed evaluation")
    st.markdown("These values come from versioned reports; generated outputs are not recomputed when this page loads.")
    metrics_path = project_path('reports/public_metrics.json')
    if metrics_path.exists():
        st.dataframe(pd.DataFrame(json.loads(metrics_path.read_text(encoding='utf-8'))['rows']), use_container_width=True, hide_index=True)
    live_path = project_path('reports/phase6_live_evaluation_status.json')
    live_status = json.loads(live_path.read_text(encoding='utf-8'))['status'] if live_path.exists() else 'not_run'
    st.caption(f'Live-provider RAG evaluation status: {live_status}. Fixture metrics are validator-only and are not live quality metrics.')

with errors_tab:
    st.subheader("Observed errors and limitations")
    st.markdown("""
- Broad and overlapping labels remain difficult, especially rare categories.
- PhoBERT did not correctly classify the broad `nhóm_nghề_khác` test class in the audited run.
- Tourism/service and sales/customer-service are a major confusion pair.
- Re-ranking improves NDCG but can reduce MRR and adds substantial CPU latency.
- Exact-quote validation proves traceability, not complete semantic entailment.
- Live-provider RAG quality, cost, and network latency have not been benchmarked.
""")
    delta_path = project_path("outputs/retrieval/reranking/query_deltas.json")
    if delta_path.exists():
        deltas = pd.DataFrame(json.loads(delta_path.read_text(encoding="utf-8")))
        st.dataframe(deltas.sort_values("ndcg@5_delta"), use_container_width=True, hide_index=True)
