import json

from src.generation.evaluation import evaluate_guardrails, load_rag_evaluation
from scripts.evaluate_live_rag import evaluate_response, load_cases, preflight
from scripts.generate_phase6_report import render
from src.utils import project_path


def test_reviewed_rag_evaluation_is_fingerprinted_and_guardrails_match_labels():
    evaluation, fingerprint = load_rag_evaluation("data/evaluation/rag_queries.json")
    metrics, rows = evaluate_guardrails(evaluation)
    assert len(fingerprint) == 64 and evaluation["version"] == "1.0"
    assert metrics["guardrail_decision_accuracy"] == 1.0
    assert all(row["correct"] for row in rows)


def test_rag_response_schema_declares_grounded_claim_and_latency_contract():
    schema = json.loads(project_path("schemas/rag_response.schema.json").read_text(encoding="utf-8"))
    required = set(schema["required"])
    assert {"predicted_category", "classifier_score", "explanation", "citations", "insufficient_evidence", "latency_breakdown"} <= required
    assert schema["$defs"]["claim"]["required"] == ["text", "source_ids", "evidence_quotes"]
    assert {'answer', 'factual_claims', 'recommendations', 'abstention_reason', 'retrieval_trace_id'} <= required


def test_live_evaluation_is_separate_and_requires_authorization(monkeypatch):
    for name in ('RAG_API_BASE', 'RAG_API_KEY', 'RAG_MODEL'): monkeypatch.delenv(name, raising=False)
    evaluation, fingerprint = load_cases('data/evaluation/rag_live_queries.json')
    report = preflight('data/evaluation/rag_live_queries.json', 'configs/rag.yaml')
    assert len(evaluation['cases']) >= 20 and len(fingerprint) == 64
    assert report['status'] == 'not_run_missing_provider_authorization' and report['metrics'] is None


def test_generated_report_uses_artifacts_and_never_labels_fixture_live():
    fixture = {'artifact_type': 'fixture_validator_evaluation', 'metrics': {'case_count': 8, 'guardrail_decision_accuracy': 1.0, 'citation_correctness': 1.0, 'unsupported_claim_rate_after_validation': 0.0, 'abstention_correctness': 1.0, 'validation_latency_p50_ms': 1.0, 'validation_latency_p95_ms': 2.0}}
    live = {'status': 'not_run_missing_provider_authorization', 'case_count': 20, 'provider': 'openai_compatible', 'model': 'not_configured', 'metrics': None}
    text = render(fixture, live)
    assert 'Fixture validator evaluation' in text and 'No live metrics exist' in text


def test_live_evaluator_does_not_credit_claim_free_abstention_with_citations():
    score = evaluate_response({'insufficient_evidence': True, 'factual_claims': []})
    assert score == {'actual_abstain': True, 'citation_contract_valid': None, 'claim_count': 0, 'structurally_unsupported_claim_count': 0}


def test_live_evaluator_requires_source_ids_and_quotes_for_each_claim():
    result = {'insufficient_evidence': False, 'factual_claims': [
        {'text': 'grounded', 'source_ids': ['source-1'], 'evidence_quotes': {'source-1': 'quote'}},
        {'text': 'missing quote', 'source_ids': ['source-2'], 'evidence_quotes': {}},
    ]}
    score = evaluate_response(result)
    assert score['citation_contract_valid'] is False
    assert score['claim_count'] == 2
    assert score['structurally_unsupported_claim_count'] == 1
