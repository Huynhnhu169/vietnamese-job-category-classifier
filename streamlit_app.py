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

st.set_page_config(page_title="JobSense AI - Phân tích việc làm", page_icon="💼", layout="wide")
theme_css = project_path("assets/jobsense.css").read_text(encoding="utf-8")
st.markdown(f"<style>{theme_css}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="brand"><div class="brand-row"><div class="brand-mark">AI</div><div><div class="brand-title">JobSense AI</div><div class="brand-subtitle">Nền tảng phân tích nghề nghiệp</div></div></div></div>
    <div class="side-label">TÍNH NĂNG</div>
    <div class="side-item active">◈ &nbsp; Phân loại công việc</div>
    <div class="side-item">⌕ &nbsp; Khám phá việc làm tương tự</div>
    <div class="side-item">✦ &nbsp; Phân tích chuyên sâu</div>
    <div class="system-card"><div class="side-label" style="margin:0 0 8px">TRẠNG THÁI HỆ THỐNG</div><div class="system-line"><span>Dịch vụ phân tích</span><i class="system-dot"></i></div><div class="system-line"><span>Dữ liệu minh họa</span><span>Sẵn sàng</span></div><div class="system-line"><span>Phiên bản</span><span>Demo</span></div></div>
    """, unsafe_allow_html=True)

st.markdown("""
<section class="hero">
  <div class="eyebrow">Nền tảng phân tích tuyển dụng ứng dụng AI</div>
  <h1>Phân tích thông tin tuyển dụng thông minh</h1>
  <p>Tự động xác định nhóm nghề, tìm kiếm các vị trí tương đồng và cung cấp nhận định dựa trên nguồn dữ liệu có thể kiểm chứng.</p>
  <div class="ready-pill"><i></i> Hệ thống đã sẵn sàng</div>
</section>
""", unsafe_allow_html=True)
state = readiness('demo' if os.getenv('APP_MODE', 'demo') == 'demo' else 'full')
if not state['ready']:
    st.warning('Phiên bản đầy đủ chưa sẵn sàng. Thành phần còn thiếu: ' + ', '.join(item['id'] for item in state['artifacts'] if not item['available']))


@st.cache_resource
def services(): return ServiceRegistry()


def show_prediction(result):
    if result.abstained: st.warning("Chưa đủ thông tin để đưa ra kết quả phân loại đáng tin cậy.")
    else: st.success(f"Nhóm nghề phù hợp nhất: {result.predicted_category.replace('_', ' ').capitalize()}")
    label = "Xác suất dự đoán" if result.is_probability else "Điểm phù hợp"
    frame = pd.DataFrame(result.top_predictions, columns=["Nhóm nghề", label])
    frame["Nhóm nghề"] = frame["Nhóm nghề"].str.replace("_", " ").str.capitalize()
    if result.is_probability: frame[label] = frame[label].map(lambda value: f"{value:.2%}")
    st.dataframe(frame, width="stretch", hide_index=True)
    if result.threshold is not None: st.caption(f"Ngưỡng xác suất từ chối phân loại: {result.threshold:.2f}")


if services().mode == "demo":
    classification_tab, search_tab, insights_tab = st.tabs(["Phân loại công việc", "Việc làm tương tự", "Phân tích chuyên sâu"])
else:
    classification_tab, search_tab, insights_tab, evaluation_tab, errors_tab = st.tabs(["Classification", "Similar Jobs", "Category Insights", "Model Evaluation", "Error Analysis"])

with classification_tab:
    st.subheader("Xác định nhóm nghề phù hợp")
    text = st.text_area("Nhập chức danh hoặc mô tả công việc", "Kỹ sư Python backend, xây dựng REST API và làm việc với SQL", key="classification_text")
    if st.button("Phân tích và phân loại", key="classify_button"):
        try: show_prediction(services().classify(text))
        except (FileNotFoundError, RuntimeError, ValueError) as exc: st.error(str(exc))
    st.caption("Điểm phù hợp thể hiện mức độ tương đồng giữa nội dung công việc và từng nhóm nghề; đây không phải là xác suất dự đoán.")

with search_tab:
    st.subheader("Khám phá các vị trí tương đồng")
    query = st.text_input("Nhập từ khóa hoặc mô tả công việc", "Python backend API", key="search_query")
    method_names = {"hybrid": "Kết hợp", "bm25": "Từ khóa (BM25)", "dense": "Ngữ nghĩa"}
    if services().mode == "demo":
        method, rerank = "hybrid", False
    else:
        method = st.selectbox("Phương thức tìm kiếm", ["hybrid", "bm25", "dense"], format_func=method_names.get)
        rerank = st.checkbox("Sử dụng mô hình xếp hạng nâng cao", value=False)
    top_k = st.slider("Số lượng kết quả hiển thị", 1, 10, 5)
    location = st.text_input("Địa điểm mong muốn", key="location_filter")
    if st.button("Tìm việc làm phù hợp", key="search_button"):
        try:
            request = SearchRequest(query=query, method=method, top_k=top_k, rerank=rerank, filters=SearchFiltersRequest(location=location or None))
            raw = services().search(request); results, response = (raw, None) if services().mode == "demo" else raw
            st.caption("Kết quả được sắp xếp theo mức độ tương đồng với nội dung tìm kiếm.")
            result_frame = pd.DataFrame(results).drop(columns=["text", "skills"], errors="ignore").rename(columns={"rank": "Hạng", "title": "Chức danh", "category": "Nhóm nghề", "location": "Địa điểm", "score": "Điểm", "stable_id": "Mã việc làm", "retrieval_method": "Phương pháp"})
            st.dataframe(result_frame, width="stretch", hide_index=True)
            if response: st.caption(f"Truy xuất {response.retrieval_latency_ms:.1f} ms | Xếp hạng lại {response.reranking_latency_ms:.1f} ms | Tổng {response.total_latency_ms:.1f} ms")
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc: st.error(str(exc))

with insights_tab:
    st.subheader("Phân tích chuyên sâu từ dữ liệu tuyển dụng")
    insight_text = st.text_area("Nhập nội dung cần phân tích", "Kỹ sư Python backend, REST API và SQL", key="insight_text")
    question = st.text_input("Câu hỏi bạn muốn làm rõ (không bắt buộc)", key="insight_question")
    if st.button("Tạo bản phân tích", key="insight_button"):
        try:
            result = services().explain(insight_text, question or None); st.session_state["insight_result"] = result
            if result["insufficient_evidence"]: st.warning("Chưa có đủ bằng chứng để tạo nội dung phân tích.")
            else:
                category_name = result['predicted_category'].replace('_', ' ').capitalize()
                st.success(f"Nhóm nghề phù hợp nhất: {category_name}")
                section_names = {"explanation": "Giải thích", "common_skills": "Kỹ năng phổ biến", "experience_summary": "Kinh nghiệm"}
                for section in ("explanation", "common_skills", "experience_summary"):
                    if result[section]: st.markdown(f"#### {section_names[section]}")
                    for claim in result[section]:
                        st.markdown(f"- {claim['text']}"); st.caption("Nguồn: " + ", ".join(claim["source_ids"]))
            latency_names = {"classifier_ms": "Phân loại", "retrieval_ms": "Truy xuất", "reranking_ms": "Xếp hạng lại", "generation_ms": "Sinh nội dung", "total_ms": "Tổng"}
            latency = result["latency_breakdown"]; st.caption(" | ".join(f"{latency_names.get(name, name)}: {value:.1f} ms" for name, value in latency.items()))
            evidence_frame = pd.DataFrame(result["evidence"]).rename(columns={"source_id": "Mã nguồn", "title": "Chức danh", "category": "Nhóm nghề", "location": "Địa điểm", "text": "Nội dung", "score": "Điểm"})
            with st.expander("Bằng chứng đã truy xuất", expanded=False): st.dataframe(evidence_frame, width="stretch")
        except Exception as exc: st.error(str(exc))

if services().mode == "demo":
    st.stop()

with evaluation_tab:
    st.subheader("Observed evaluation")
    st.markdown("These values come from versioned reports; generated outputs are not recomputed when this page loads.")
    metrics_path = project_path('configs/public_metrics.json')
    if metrics_path.exists():
        st.dataframe(pd.DataFrame(json.loads(metrics_path.read_text(encoding='utf-8'))['rows']), width="stretch", hide_index=True)
    live_path = project_path('data/evaluation/phase6_live_evaluation_status.json')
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
        st.dataframe(deltas.sort_values("ndcg@5_delta"), width="stretch", hide_index=True)
