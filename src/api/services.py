from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.predict import PredictionResult, _looks_corrupted, validate_artifact_compatibility
from src.preprocess import clean_text
from src.retrieval.core import SearchFilters, tokenize_vietnamese
from src.reranking_cli import create_wrapper, load_reranking_config
from src.generation.core import GroundedInsightsPipeline
from src.generation.providers import provider_from_environment
from src.utils import load_config, project_path
from src.artifacts import readiness


class ServiceUnavailable(RuntimeError): pass


class LocalClassifier:
    def __init__(self, artifact_path: str):
        path = project_path(artifact_path)
        if not path.exists(): raise ServiceUnavailable(f"Classifier artifact not found: {artifact_path}")
        self.artifact = joblib.load(path); validate_artifact_compatibility(self.artifact)

    @property
    def categories(self): return [str(value) for value in self.artifact["classifier"].classes_]

    def predict(self, text: str) -> PredictionResult:
        if _looks_corrupted(text): raise ValueError("Input appears to contain mojibake; provide UTF-8 text")
        cleaned = clean_text(text)
        if not cleaned: raise ValueError("Input text is empty after preprocessing")
        model = self.artifact["classifier"]; features = self.artifact["vectorizer"].transform([cleaned])
        calibrated = bool(self.artifact.get("is_calibrated", False))
        if calibrated:
            values = np.asarray(model.predict_proba(features)[0]); label = "probability"
        elif hasattr(model, "decision_function"):
            values = np.atleast_1d(model.decision_function(features)[0]); label = "score"
        else:
            values = np.asarray(model.predict_proba(features)[0]); label = "score"
        order = np.argsort(values)[::-1][:3]; top = [(str(model.classes_[i]), float(values[i])) for i in order]
        threshold = float(self.artifact["abstention_threshold"]) if calibrated and self.artifact.get("abstention_threshold") is not None else None
        abstained = bool(threshold is not None and top[0][1] < threshold)
        return PredictionResult(None if abstained else top[0][0], top, label, calibrated, abstained, "Không đủ độ tin cậy để phân loại" if abstained else "Phân loại thành công", threshold)


class DemoServices:
    KEYWORDS = {
        "công_nghệ_thông_tin_kỹ_thuật_số": {"python", "api", "sql", "machine", "data", "docker", "developer", "backend"},
        "tài_chính_kế_toán_ngân_hàng_bảo_hiểm": {"kế", "toán", "tài", "chính", "công", "nợ"},
        "kinh_doanh_bán_hàng_chăm_sóc_khách_hàng": {"kinh", "doanh", "sales", "khách", "hàng", "crm"},
        "marketing_truyền_thông_quảng_cáo_nội_dung": {"marketing", "seo", "content", "quảng", "cáo"},
        "logistics_vận_tải_chuỗi_cung_ứng": {"logistics", "vận", "tải", "xuất", "nhập"},
        "giáo_dục_đào_tạo_nghiên_cứu": {"giáo", "viên", "giảng", "dạy", "học"},
    }

    def __init__(self, sample_path: str):
        self.corpus = pd.read_csv(project_path(sample_path), encoding="utf-8").fillna("")
        self.corpus["document_id"] = self.corpus.apply(lambda row: "demo:" + hashlib.sha256((row.job_id + row.title).encode("utf-8")).hexdigest()[:24], axis=1)

    @property
    def categories(self): return sorted(self.corpus.category.unique().tolist())

    def classify(self, text: str) -> PredictionResult:
        tokens = set(tokenize_vietnamese(text)); ranked = sorted(((category, len(tokens & words)) for category, words in self.KEYWORDS.items()), key=lambda item: (-item[1], item[0]))
        top = [(category, float(score)) for category, score in ranked[:3]]
        abstained = not top or top[0][1] <= 0
        return PredictionResult(None if abstained else top[0][0], top, "score", False, abstained, "Không đủ bằng chứng trong demo để phân loại" if abstained else "Demo heuristic; không phải xác suất", None)

    def search(self, query: str, top_k: int, filters: dict) -> list[dict]:
        query_tokens = set(tokenize_vietnamese(query)); rows = []
        for row in self.corpus.itertuples():
            if any(value and value.casefold() not in str(getattr(row, field)).casefold() for field, value in filters.items()): continue
            document = f"{row.title} {row.description} {row.skills}"; tokens = set(tokenize_vietnamese(document)); score = len(query_tokens & tokens) / max(1, len(query_tokens | tokens))
            if score > 0: rows.append((score, row, document))
        rows.sort(key=lambda item: (-item[0], item[1].document_id))
        return [{"rank": rank, "document_id": row.document_id, "source_job_id": row.job_id, "title": row.title, "category": row.category, "location": row.location, "experience": row.experience, "contract_type": row.contract_type, "salary": "", "retrieval_score": float(score), "retrieval_score_type": "token_jaccard_demo", "cross_encoder_score": None, "text": document, "skills": row.skills} for rank, (score, row, document) in enumerate(rows[:top_k], 1)]

    def explain(self, text: str, question: str | None):
        started = time.perf_counter(); prediction = self.classify(text); classified = time.perf_counter(); evidence = self.search(text, 5, {}); retrieved = time.perf_counter()
        if prediction.abstained or len(evidence) < 1:
            return {"predicted_category": prediction.predicted_category, "classifier_score": {"value": prediction.top_predictions[0][1] if prediction.top_predictions else 0, "label": "score", "is_probability": False, "threshold": None}, "explanation": [], "common_skills": [], "experience_summary": [], "search_keywords": [], "related_categories": [], "citations": [], "evidence": evidence, "insufficient_evidence": True, "warning": "demo_insufficient_evidence", "latency_breakdown": {"classifier_ms": (classified-started)*1000, "retrieval_ms": (retrieved-classified)*1000, "reranking_ms": 0, "generation_ms": 0, "total_ms": (time.perf_counter()-started)*1000}, "provider": "demo-extractive"}
        first = evidence[0]; source = first["document_id"]
        explanation = [{"text": f"Tin tương tự có tiêu đề: {first['title']}.", "source_ids": [source], "evidence_quotes": {source: first["title"]}}]
        skills = [{"text": f"Kỹ năng được nêu: {first['skills']}.", "source_ids": [source], "evidence_quotes": {source: first["skills"]}}] if first["skills"] else []
        citation = {key: first[key] for key in ("document_id", "source_job_id", "title", "category", "location", "experience", "contract_type")}
        return {"predicted_category": prediction.predicted_category, "classifier_score": {"value": prediction.top_predictions[0][1], "label": "score", "is_probability": False, "threshold": None}, "explanation": explanation, "common_skills": skills, "experience_summary": [], "search_keywords": tokenize_vietnamese(first["title"])[:5], "related_categories": [], "citations": [citation], "evidence": evidence, "insufficient_evidence": False, "warning": "Demo mode uses deterministic extraction, not an LLM", "latency_breakdown": {"classifier_ms": (classified-started)*1000, "retrieval_ms": (retrieved-classified)*1000, "reranking_ms": 0, "generation_ms": 0, "total_ms": (time.perf_counter()-started)*1000}, "provider": "demo-extractive"}


class ServiceRegistry:
    def __init__(self, app_config_path: str = "configs/app.yaml"):
        self.settings = load_config(app_config_path)["app"]
        self.mode = os.getenv("APP_MODE", self.settings["mode"])
        if self.mode == 'local': self.mode = 'full'
        if self.mode not in {"demo", "full"}: raise ValueError("APP_MODE must be demo or full")
        self.model_config = load_config(self.settings["model_config"])["classification"]
        self.provider_config = load_config(self.settings["provider_config"])["provider"]
        self._lock = threading.RLock(); self._demo = self._classifier = self._wrapper = self._pipeline = None

    def demo(self):
        with self._lock:
            if self._demo is None: self._demo = DemoServices(self.settings["sample_path"])
            return self._demo

    def classifier(self):
        if self.mode == "demo": return self.demo()
        with self._lock:
            if self._classifier is None: self._classifier = LocalClassifier(self.model_config["artifact_path"])
            return self._classifier

    def wrapper(self):
        with self._lock:
            if self._wrapper is None: self._wrapper = create_wrapper(load_reranking_config(self.settings["retrieval_config"]))[0]
            return self._wrapper

    def pipeline(self):
        with self._lock:
            if self._pipeline is None:
                rag_config = load_reranking_config(self.settings["rag_config"])
                provider_settings = {**rag_config["rag"], **self.provider_config, "provider": self.provider_config["kind"]}
                provider = provider_from_environment(provider_settings)
                self._pipeline = GroundedInsightsPipeline(self.classifier().predict, self.wrapper(), provider, rag_config["rag"])
            return self._pipeline

    def categories(self): return self.classifier().categories

    def classify(self, text): return self.demo().classify(text) if self.mode == "demo" else self.classifier().predict(text)

    def search(self, request):
        if self.mode == "demo": return self.demo().search(request.query, request.top_k, request.filters.model_dump(exclude_none=True))
        filters = SearchFilters(**request.filters.model_dump())
        if request.rerank:
            if request.method != "hybrid": raise ValueError("Re-ranking requires method=hybrid")
            response = self.wrapper().search(request.query, request.top_k, filters, enabled=True)
            return [asdict(item) for item in response.results], response
        results = self.wrapper().retriever.search(request.query, request.method, request.top_k, filters)
        return [{"rank": item.rank, "document_id": item.document_id, "source_job_id": item.source_job_id, "title": item.title, "category": item.category, "location": item.location, "experience": item.experience, "contract_type": item.contract_type, "salary": item.salary, "retrieval_score": item.score, "retrieval_score_type": item.score_type, "cross_encoder_score": None} for item in results], None

    def explain(self, text, question): return self.demo().explain(text, question) if self.mode == "demo" else self.pipeline().run(text, question)

    def health(self):
        provider_ready = self.mode == "demo" or all(os.getenv(name) for name in self.provider_config["required_environment"])
        state = readiness(self.mode)
        missing = [item['id'] for item in state['artifacts'] if not item['available']]
        artifact_ready = self.mode == "demo" or project_path(self.model_config["artifact_path"]).exists()
        retrieval_ready = self.mode == "demo" or (state['ready'] and project_path("outputs/retrieval/corpus.csv").exists())
        detail = None if not missing else 'missing artifacts: ' + ', '.join(missing)
        components = {"classifier": {"available": artifact_ready, "loaded": self._demo is not None if self.mode == "demo" else self._classifier is not None, 'detail': None if artifact_ready else detail}, "retrieval": {"available": retrieval_ready, "loaded": self._demo is not None if self.mode == "demo" else self._wrapper is not None, 'detail': None if retrieval_ready else detail}, "provider": {"available": provider_ready, "loaded": self._demo is not None if self.mode == "demo" else self._pipeline is not None, 'detail': None if provider_ready else 'missing provider environment variables'}}
        return components
