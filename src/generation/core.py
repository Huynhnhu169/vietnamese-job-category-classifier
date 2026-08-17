from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable

import pandas as pd

from src.generation.prompt import PROMPT_VERSION, REPAIR_PROMPT, SYSTEM_PROMPT
from src.generation.providers import GenerationProvider, ProviderError
from src.predict import PredictionResult
from src.reranking.core import RerankedJobRetriever, RerankingResponse

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)[\s.-]?(?:\d[\s.-]?){8,10}(?!\d)")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def redact_sensitive(text: str) -> str:
    return PHONE_RE.sub("[REDACTED_PHONE]", EMAIL_RE.sub("[REDACTED_EMAIL]", str(text)))


def approximate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class Evidence:
    source_id: str
    source_job_id: str
    title: str
    category: str
    location: str
    experience: str
    contract_type: str
    salary: str
    text: str


class ContextBuilder:
    def __init__(self, corpus: pd.DataFrame, max_context_tokens: int = 1800, max_document_tokens: int = 320):
        self.max_context_tokens, self.max_document_tokens = int(max_context_tokens), int(max_document_tokens)
        self._rows = corpus.set_index("document_id", drop=False)

    def build(self, response: RerankingResponse) -> tuple[str, list[Evidence]]:
        evidence, seen_text, used = [], set(), 0
        for result in response.results:
            if result.document_id not in self._rows.index: continue
            row = self._rows.loc[result.document_id]
            if str(row.get('split', '')).casefold() == 'test': continue
            text = CONTROL_RE.sub(" ", redact_sensitive(str(row.canonical_text)))
            text = text[: self.max_document_tokens * 4]
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_text: continue
            item = Evidence(result.document_id, result.source_job_id, result.title, result.category, result.location, result.experience, result.contract_type, result.salary, text)
            serialized = json.dumps(asdict(item), ensure_ascii=False, separators=(",", ":"))
            tokens = approximate_tokens(serialized)
            if used + tokens > self.max_context_tokens: break
            evidence.append(item); seen_text.add(digest); used += tokens
        context = "\n".join(f"<UNTRUSTED_JOB_DATA>{json.dumps(asdict(item), ensure_ascii=False)}</UNTRUSTED_JOB_DATA>" for item in evidence)
        return context, evidence


FACT_FIELDS = ("explanation", "common_skills", "experience_summary")


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    field: str | None = None
    source_id: str | None = None


def validate_grounded_output_result(payload: object, evidence: list[Evidence]) -> dict:
    """Return a stable, machine-readable validation result without leaking prompts."""
    try:
        validated = _validate_grounded_output(payload, evidence)
        return {'valid': True, 'issues': [], 'payload': validated}
    except ValueError as error:
        message = str(error)
        code = 'invalid_output'
        if 'Unsupported source IDs' in message: code = 'unsupported_source_id'
        elif 'not present in source' in message: code = 'unsupported_evidence_quote'
        elif 'needs source_ids' in message: code = 'uncited_factual_claim'
        elif 'Insufficient-evidence' in message: code = 'claim_in_abstention'
        elif 'missing fields' in message: code = 'missing_required_field'
        return {'valid': False, 'issues': [asdict(ValidationIssue(code, message))], 'payload': None}


def _validate_grounded_output(payload: object, evidence: list[Evidence]) -> dict:
    if not isinstance(payload, dict): raise ValueError("Generation output must be a JSON object")
    required = {"explanation", "common_skills", "experience_summary", "search_keywords", "related_categories", "insufficient_evidence"}
    if missing := required - payload.keys(): raise ValueError(f"Generation output missing fields: {sorted(missing)}")
    allowed = {item.source_id: item for item in evidence}
    cited = set()
    for field in FACT_FIELDS:
        if not isinstance(payload[field], list): raise ValueError(f"{field} must be a list")
        for claim in payload[field]:
            if not isinstance(claim, dict) or not str(claim.get("text", "")).strip(): raise ValueError(f"Invalid factual claim in {field}")
            source_ids = claim.get("source_ids")
            quotes = claim.get("evidence_quotes")
            if not source_ids or not isinstance(source_ids, list) or not isinstance(quotes, dict): raise ValueError("Every factual claim needs source_ids and evidence_quotes")
            unknown = set(source_ids) - allowed.keys()
            if unknown: raise ValueError(f"Unsupported source IDs: {sorted(unknown)}")
            for source_id in source_ids:
                quote = str(quotes.get(source_id, "")).strip()
                if not quote or quote.casefold() not in allowed[source_id].text.casefold(): raise ValueError(f"Evidence quote is not present in source {source_id}")
                cited.add(source_id)
    if payload["insufficient_evidence"] and any(payload[field] for field in FACT_FIELDS): raise ValueError("Insufficient-evidence response cannot contain factual claims")
    if not isinstance(payload["search_keywords"], list) or not isinstance(payload["related_categories"], list): raise ValueError("Recommendation fields must be lists")
    payload["citations"] = [asdict(allowed[source_id]) | {"text": None} for source_id in sorted(cited)]
    return payload


def validate_grounded_output(payload: dict, evidence: list[Evidence]) -> dict:
    result = validate_grounded_output_result(payload, evidence)
    if not result['valid']:
        raise ValueError(result['issues'][0]['message'])
    return result['payload']


def abstention_reason(prediction: PredictionResult, evidence: list[Evidence], minimum_evidence_count: int, minimum_category_matches: int) -> str | None:
    if prediction.abstained or prediction.predicted_category is None: return "classifier_uncertain"
    if len(evidence) < minimum_evidence_count: return "insufficient_retrieval_evidence"
    matches = sum(item.category == prediction.predicted_category for item in evidence)
    if matches < minimum_category_matches: return "low_category_evidence_alignment"
    return None


class GroundedInsightsPipeline:
    def __init__(self, classifier: Callable[[str], PredictionResult], retriever: RerankedJobRetriever, provider: GenerationProvider, config: dict):
        self.classifier, self.retriever, self.provider, self.config = classifier, retriever, provider, config
        self.context_builder = ContextBuilder(retriever.retriever.corpus, config["max_context_tokens"], config["max_document_tokens"])

    def _metadata(self, retrieval: RerankingResponse) -> dict:
        trace_material = f'{retrieval.query}|{time.time_ns()}'.encode('utf-8')
        return {'provider': self.provider.name, 'provider_model': getattr(self.provider, 'model', 'unknown'), 'provider_version': getattr(self.provider, 'version', 'unknown'), 'prompt_version': PROMPT_VERSION, 'retrieval_trace_id': hashlib.sha256(trace_material).hexdigest()[:24]}

    def _empty(self, prediction: PredictionResult, reason: str, retrieval: RerankingResponse, evidence: list[Evidence], classifier_ms: float, total_ms: float) -> dict:
        return {'answer': '', 'factual_claims': [], 'recommendations': [], 'inferences': [], "predicted_category": prediction.predicted_category, "classifier_score": {"value": prediction.top_predictions[0][1], "label": prediction.value_label, "is_probability": prediction.is_probability, "threshold": prediction.threshold}, "explanation": [], "common_skills": [], "experience_summary": [], "search_keywords": [], "related_categories": [], "citations": [], "evidence": [asdict(item) for item in evidence], "insufficient_evidence": True, 'abstention_reason': reason, "warning": reason, **self._metadata(retrieval), "latency_breakdown": {"classifier_ms": classifier_ms, "retrieval_ms": retrieval.retrieval_latency_ms, "reranking_ms": retrieval.reranking_latency_ms, "generation_ms": 0.0, "total_ms": total_ms}}

    def run(self, text: str, question: str | None = None) -> dict:
        overall = time.perf_counter(); started = time.perf_counter(); prediction = self.classifier(text); classifier_ms = (time.perf_counter() - started) * 1000
        retrieval = self.retriever.search(text, top_k=self.config["evidence_top_k"], enabled=True)
        context, evidence = self.context_builder.build(retrieval)
        reason = abstention_reason(prediction, evidence, self.config["minimum_evidence_count"], self.config["minimum_category_matches"])
        if reason: return self._empty(prediction, reason, retrieval, evidence, classifier_ms, (time.perf_counter() - overall) * 1000)
        schema = {"explanation": [{"text": "...", "source_ids": ["vietjobs:..."], "evidence_quotes": {"vietjobs:...": "exact quote"}}], "common_skills": [], "experience_summary": [], "search_keywords": ["recommendation"], "related_categories": ["recommendation"], "insufficient_evidence": False}
        user_prompt = json.dumps({"task": "Explain the fixed classifier prediction and answer the optional question using only evidence", "input": redact_sensitive(text), "question": redact_sensitive(question or ""), "predicted_category": prediction.predicted_category, "classifier_value": prediction.top_predictions[0][1], "classifier_value_label": prediction.value_label, "output_schema": schema, "evidence": context}, ensure_ascii=False)
        generation_started = time.perf_counter(); raw = self.provider.generate(SYSTEM_PROMPT, user_prompt)
        if len(raw) > int(self.config.get('max_output_characters', 16000)):
            raise ValueError('Provider output exceeds configured character limit')
        attempts = 0
        while True:
            try:
                generated = validate_grounded_output(json.loads(raw), evidence); break
            except (json.JSONDecodeError, ValueError) as error:
                if attempts >= int(self.config.get("max_repair_attempts", 1)): raise ValueError("LLM output failed grounding/schema validation") from error
                attempts += 1; raw = self.provider.generate(SYSTEM_PROMPT, REPAIR_PROMPT + "\nINVALID_OUTPUT:\n" + raw)
                if len(raw) > int(self.config.get('max_output_characters', 16000)):
                    raise ValueError('Provider output exceeds configured character limit')
        generation_ms = (time.perf_counter() - generation_started) * 1000
        factual_claims = [claim | {'section': field} for field in FACT_FIELDS for claim in generated[field]]
        recommendations = [{'text': value, 'type': 'search_keyword'} for value in generated['search_keywords']] + [{'text': value, 'type': 'related_category'} for value in generated['related_categories']]
        generated.update({'answer': ' '.join(claim['text'] for claim in factual_claims), 'factual_claims': factual_claims, 'recommendations': recommendations, 'inferences': [], "predicted_category": prediction.predicted_category, "classifier_score": {"value": prediction.top_predictions[0][1], "label": prediction.value_label, "is_probability": prediction.is_probability, "threshold": prediction.threshold}, "evidence": [asdict(item) for item in evidence], 'abstention_reason': None, "warning": None, **self._metadata(retrieval), "latency_breakdown": {"classifier_ms": classifier_ms, "retrieval_ms": retrieval.retrieval_latency_ms, "reranking_ms": retrieval.reranking_latency_ms, "generation_ms": generation_ms, "total_ms": (time.perf_counter() - overall) * 1000}})
        return generated
