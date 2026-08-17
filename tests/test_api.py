import os

os.environ["APP_MODE"] = "demo"

from starlette.testclient import TestClient
from src.api.main import app, registry
from src.api.services import ServiceRegistry, ServiceUnavailable
from src.generation.providers import ProviderError, ProviderTimeout

client = TestClient(app)


def test_health_distinguishes_liveness_and_readiness():
    response = client.get("/health"); assert response.status_code == 200
    body = response.json(); assert body["service_healthy"] and body["model_ready"] and body["mode"] == "demo"
    assert set(body["components"]) == {"classifier", "retrieval", "provider"}
    assert response.headers['X-Request-ID']


def test_categories_and_classify_probability_terminology():
    assert client.get("/categories").json()["categories"]
    response = client.post("/classify", json={"text": "Kỹ sư Python backend và SQL"}); assert response.status_code == 200
    body = response.json(); assert body["value_label"] == "score" and not body["is_probability"]
    assert "confidence" not in response.text.casefold()


def test_search_and_explain_have_traceable_ids():
    search = client.post("/search", json={"query": "Python backend API", "top_k": 3, "method": "hybrid"}); assert search.status_code == 200
    result = search.json()["results"][0]; assert result["document_id"].startswith("demo:") and result["retrieval_score_type"] == "token_jaccard_demo"
    explain = client.post("/explain", json={"text": "Python backend API", "question": "Kỹ năng nào được nêu?"}); assert explain.status_code == 200
    body = explain.json(); assert not body["insufficient_evidence"] and body["citations"]
    assert body["explanation"][0]["source_ids"][0] == body["citations"][0]["document_id"]


def test_input_validation_and_structured_error():
    response = client.post("/classify", json={"text": "   "}); assert response.status_code == 422
    assert set(response.json()["error"]) == {"code", "message", "request_id"}
    response = client.post("/search", json={"query": "python", "top_k": 100}); assert response.status_code == 422


def test_openapi_contains_required_endpoints():
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/categories", "/classify", "/search", "/explain"} <= set(paths)


def test_full_mode_reports_missing_artifacts_without_demo_fallback(monkeypatch):
    monkeypatch.setenv('APP_MODE', 'full')
    full = ServiceRegistry()
    components = full.health()
    assert not components['retrieval']['available']
    assert 'missing artifacts' in components['retrieval']['detail']


def test_structured_provider_errors(monkeypatch):
    monkeypatch.setattr(registry, 'explain', lambda *_: (_ for _ in ()).throw(ProviderError('sanitized failure')))
    response = client.post('/explain', json={'text': 'Python backend'})
    assert response.status_code == 502 and response.json()['error']['code'] == 'provider_error'
    assert 'request_id' in response.json()['error']


def test_structured_provider_timeout(monkeypatch):
    monkeypatch.setattr(registry, 'explain', lambda *_: (_ for _ in ()).throw(ProviderTimeout('provider timed out')))
    response = client.post('/explain', json={'text': 'Python backend'})
    assert response.status_code == 504 and response.json()['error']['code'] == 'provider_timeout'


def test_structured_missing_component(monkeypatch):
    monkeypatch.setattr(registry, 'categories', lambda: (_ for _ in ()).throw(ServiceUnavailable('artifact unavailable')))
    response = client.get('/categories')
    assert response.status_code == 503 and response.json()['error']['code'] == 'component_unavailable'
