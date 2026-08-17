from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorDetail(StrictModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(StrictModel): error: ErrorDetail


class ComponentHealth(StrictModel):
    available: bool
    loaded: bool
    detail: str | None = None


class HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    mode: Literal["demo", "full"]
    service_healthy: bool
    model_ready: bool
    components: dict[str, ComponentHealth]
    version: str


class CategoriesResponse(StrictModel): categories: list[str]


class TextRequest(StrictModel):
    text: str = Field(min_length=1, max_length=12000)

    @field_validator("text")
    @classmethod
    def not_whitespace(cls, value: str) -> str:
        if not value.strip(): raise ValueError("text must contain non-whitespace characters")
        return value


class RankedCategory(StrictModel): category: str; value: float


class ClassifyResponse(StrictModel):
    predicted_category: str | None
    predictions: list[RankedCategory]
    value_label: Literal["probability", "score"]
    is_probability: bool
    abstained: bool
    message: str
    threshold: float | None
    latency_ms: float
    mode: Literal["demo", "full"]


class SearchFiltersRequest(StrictModel):
    category: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=200)
    experience: str | None = Field(default=None, max_length=200)
    contract_type: str | None = Field(default=None, max_length=200)


class SearchRequest(StrictModel):
    query: str = Field(min_length=1, max_length=4000)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False
    filters: SearchFiltersRequest = Field(default_factory=SearchFiltersRequest)

    @field_validator("query")
    @classmethod
    def query_not_whitespace(cls, value: str) -> str:
        if not value.strip(): raise ValueError("query must contain non-whitespace characters")
        return value


class SearchResult(StrictModel):
    rank: int; document_id: str; source_job_id: str; title: str; category: str
    location: str = ""; experience: str = ""; contract_type: str = ""; salary: str = ""
    retrieval_score: float; retrieval_score_type: str; cross_encoder_score: float | None = None


class SearchResponse(StrictModel):
    results: list[SearchResult]
    method: str
    reranking_enabled: bool
    score_note: str
    latency_breakdown: dict[str, float]
    mode: Literal["demo", "full"]


class ExplainRequest(TextRequest): question: str | None = Field(default=None, max_length=4000)


class ExplainResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    predicted_category: str | None
    answer: str = ''
    factual_claims: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    inferences: list[dict[str, Any]] = Field(default_factory=list)
    classifier_score: dict[str, Any]
    explanation: list[dict[str, Any]]
    common_skills: list[dict[str, Any]]
    experience_summary: list[dict[str, Any]]
    search_keywords: list[str]
    related_categories: list[str]
    citations: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    insufficient_evidence: bool
    abstention_reason: str | None = None
    warning: str | None
    provider: str
    provider_model: str = 'not_applicable'
    provider_version: str = 'not_applicable'
    retrieval_trace_id: str = 'not_available'
    prompt_version: str = 'demo-extractive-v1'
    latency_breakdown: dict[str, float]
