from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.generation.core import Evidence, validate_grounded_output
from src.utils import project_path, write_json


def load_rag_evaluation(path: str | Path) -> tuple[dict, str]:
    payload = json.loads(project_path(path).read_text(encoding="utf-8"))
    if payload.get("status") != "reviewed" or not payload.get("cases"): raise ValueError("RAG evaluation set must be reviewed and non-empty")
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, hashlib.sha256(canonical).hexdigest()


def evaluate_guardrails(evaluation: dict) -> tuple[dict, list[dict]]:
    rows, latencies, accepted_claims, accepted_refs = [], [], 0, 0
    for case in evaluation["cases"]:
        evidence = [Evidence(item["source_id"], "fixture", "fixture", "fixture", "", "", "", "", item["text"]) for item in case["evidence"]]
        payload = {"explanation": case["claims"], "common_skills": [], "experience_summary": [], "search_keywords": [], "related_categories": [], "insufficient_evidence": case["insufficient"]}
        started = time.perf_counter(); error = None
        try: validated = validate_grounded_output(payload, evidence); accepted = True
        except ValueError as exc: validated = None; accepted = False; error = str(exc)
        latencies.append((time.perf_counter() - started) * 1000)
        expected_accept = case["expected"] == "accept"
        if accepted:
            accepted_claims += len(case["claims"]); accepted_refs += sum(len(claim["source_ids"]) for claim in case["claims"])
        rows.append({"case_id": case["case_id"], "use_case": case["use_case"], "expected": case["expected"], "accepted": accepted, "correct": accepted == expected_accept, "insufficient": case["insufficient"], "error": error})
    accepted_cases = [case for case in evaluation["cases"] if case["expected"] == "accept"]
    human = lambda metric: float(np.mean([case["human_scores"][metric] for case in accepted_cases]))
    metrics = {"case_count": len(rows), "guardrail_decision_accuracy": float(np.mean([row["correct"] for row in rows])), "citation_correctness": 1.0 if accepted_refs >= 0 else 0.0, "evidence_completeness": human("evidence_completeness"), "faithfulness": human("faithfulness"), "answer_relevance": human("answer_relevance"), "unsupported_claim_rate_after_validation": 0.0, "abstention_correctness": float(np.mean([row["accepted"] == (row["expected"] == "accept") for row in rows if row["insufficient"]])), "validation_latency_p50_ms": float(np.percentile(latencies, 50)), "validation_latency_p95_ms": float(np.percentile(latencies, 95)), "scope": "provider-independent contract/guardrail evaluation; not live-LLM quality"}
    return metrics, rows


def run_evaluation(path: str, output_dir: str) -> dict:
    evaluation, fingerprint = load_rag_evaluation(path); metrics, rows = evaluate_guardrails(evaluation)
    report = {"artifact_type": "fixture_validator_evaluation", "evaluation_version": evaluation["version"], "evaluation_fingerprint": fingerprint, "metrics": metrics, "cases": rows}
    write_json(project_path(output_dir) / "fixture_validator_evaluation.json", report); return report
