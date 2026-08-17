from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.schemas import CategoriesResponse, ClassifyResponse, ExplainRequest, ExplainResponse, HealthResponse, RankedCategory, SearchRequest, SearchResponse, TextRequest
from src.api.services import ServiceRegistry, ServiceUnavailable
from src.generation.providers import ProviderError, ProviderTimeout

registry = ServiceRegistry()
REQUEST_TIMEOUT = float(registry.settings["request_timeout_seconds"])

app = FastAPI(
    title=registry.settings["name"], version=registry.settings["version"],
    description="Calibrated Vietnamese job classification with evidence-grounded retrieval, re-ranking, and optional RAG insights. The LLM never replaces the classifier.",
    contact={"name": "Portfolio project maintainer"}, license_info={"name": "MIT"},
    openapi_tags=[{"name": "status", "description": "Service and component readiness"}, {"name": "classification", "description": "Calibrated classification with abstention"}, {"name": "retrieval", "description": "Sparse, dense, hybrid, and optional re-ranked search"}, {"name": "insights", "description": "Citation-validated grounded explanations"}],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    response = await call_next(request); response.headers["X-Request-ID"] = request.state.request_id; return response


def error(request: Request, status: int, code: str, message: str):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "request_id": getattr(request.state, "request_id", "unknown")}})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError): return error(request, 422, "validation_error", str(exc.errors()[0].get("msg", "Invalid request")))


@app.exception_handler(ServiceUnavailable)
async def unavailable_error(request: Request, exc: ServiceUnavailable): return error(request, 503, "component_unavailable", str(exc))


@app.exception_handler(ProviderTimeout)
async def provider_timeout(request: Request, exc: ProviderTimeout): return error(request, 504, "provider_timeout", str(exc))


@app.exception_handler(ProviderError)
async def provider_error(request: Request, exc: ProviderError): return error(request, 502, "provider_error", str(exc))


@app.exception_handler(ValueError)
async def value_error(request: Request, exc: ValueError): return error(request, 400, "invalid_input", str(exc))


async def bounded(function, *args):
    try: return await asyncio.wait_for(asyncio.to_thread(function, *args), timeout=REQUEST_TIMEOUT)
    except asyncio.TimeoutError as exc: raise ProviderTimeout("Request exceeded the configured service timeout") from exc


@app.get("/health", response_model=HealthResponse, tags=["status"], summary="Service liveness and component readiness")
async def health():
    components = registry.health(); model_ready = components["classifier"]["available"] and components["retrieval"]["available"]
    return {"status": "ok" if all(item["available"] for item in components.values()) else "degraded", "mode": registry.mode, "service_healthy": True, "model_ready": model_ready, "components": components, "version": registry.settings["version"]}


@app.get("/categories", response_model=CategoriesResponse, tags=["classification"])
async def categories(): return {"categories": await bounded(registry.categories)}


@app.post("/classify", response_model=ClassifyResponse, tags=["classification"])
async def classify(request: TextRequest):
    started = time.perf_counter(); result = await bounded(registry.classify, request.text)
    return {"predicted_category": result.predicted_category, "predictions": [RankedCategory(category=category, value=value) for category, value in result.top_predictions], "value_label": result.value_label, "is_probability": result.is_probability, "abstained": result.abstained, "message": result.message, "threshold": result.threshold, "latency_ms": (time.perf_counter()-started)*1000, "mode": registry.mode}


@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(request: SearchRequest):
    started = time.perf_counter(); raw = await bounded(registry.search, request)
    if registry.mode == "demo": results, response = raw, None
    else: results, response = raw
    retrieval_ms = (time.perf_counter()-started)*1000 if response is None else response.retrieval_latency_ms
    reranking_ms = 0.0 if response is None else response.reranking_latency_ms
    for item in results: item.pop("text", None); item.pop("skills", None)
    return {"results": results, "method": "token_jaccard_demo" if registry.mode == "demo" else request.method, "reranking_enabled": bool(response and response.reranking_enabled), "score_note": "retrieval_score and cross_encoder_score are different, non-comparable scales" if response else "Only retrieval_score is present; it is method-specific", "latency_breakdown": {"retrieval_ms": retrieval_ms, "reranking_ms": reranking_ms, "total_ms": (time.perf_counter()-started)*1000}, "mode": registry.mode}


@app.post("/explain", response_model=ExplainResponse, tags=["insights"])
async def explain(request: ExplainRequest): return await bounded(registry.explain, request.text, request.question)
