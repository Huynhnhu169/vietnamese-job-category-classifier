from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.api.services import ServiceRegistry
from src.utils import project_path, write_json

REQUIRED_ENV = ('RAG_API_BASE', 'RAG_API_KEY', 'RAG_MODEL')


def fingerprint(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def load_cases(path: str) -> tuple[dict, str]:
    payload = json.loads(project_path(path).read_text(encoding='utf-8'))
    cases = payload.get('cases', [])
    if payload.get('status') != 'reviewed_sanitized' or len(cases) < 20:
        raise ValueError('Live evaluation requires at least 20 reviewed_sanitized cases')
    if len({case['case_id'] for case in cases}) != len(cases):
        raise ValueError('Duplicate live evaluation case_id')
    return payload, fingerprint(payload)


def git_commit() -> str:
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=project_path('.'), text=True, encoding='utf-8', capture_output=True, check=False).stdout.strip() or 'unavailable'


def preflight(path: str, config_path: str) -> dict:
    evaluation, evaluation_hash = load_cases(path)
    missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    config = project_path(config_path).read_bytes()
    return {
        'artifact_type': 'live_provider_rag_evaluation',
        'status': 'not_run_missing_provider_authorization' if missing else 'ready_requires_explicit_authorization',
        'case_count': len(evaluation['cases']),
        'evaluation_set_hash': evaluation_hash,
        'config_hash': hashlib.sha256(config).hexdigest(),
        'git_commit': git_commit(),
        'provider': os.getenv('RAG_PROVIDER', 'openai_compatible'),
        'model': os.getenv('RAG_MODEL', 'not_configured'),
        'missing_environment_variables': missing,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'runtime': {'python': platform.python_version(), 'platform': platform.system()},
        'metrics': None,
        'cases': [],
    }


def evaluate_response(result: dict | None) -> dict:
    # Score structural properties that do not require a human judge.
    if result is None:
        return {'actual_abstain': None, 'citation_contract_valid': None, 'claim_count': None, 'structurally_unsupported_claim_count': None}
    claims = result.get('factual_claims', [])
    if not isinstance(claims, list):
        claims, unsupported = [], 1
    else:
        unsupported = 0
    for claim in claims:
        if not isinstance(claim, dict):
            unsupported += 1
            continue
        source_ids, quotes = claim.get('source_ids'), claim.get('evidence_quotes')
        if (not isinstance(source_ids, list) or not source_ids or not isinstance(quotes, dict)
                or any(not isinstance(source_id, str) or not source_id or not isinstance(quotes.get(source_id), str) or not quotes[source_id].strip() for source_id in source_ids)):
            unsupported += 1
    citation_valid = None if not claims and result.get('insufficient_evidence') is True else unsupported == 0 and bool(claims)
    return {'actual_abstain': result.get('insufficient_evidence'), 'citation_contract_valid': citation_valid,
            'claim_count': len(claims), 'structurally_unsupported_claim_count': unsupported}


def run_live(path: str, config_path: str) -> dict:
    report = preflight(path, config_path)
    if report['missing_environment_variables']:
        raise RuntimeError('Missing provider environment variables; run preflight without --authorize-live-provider')
    os.environ['APP_MODE'] = 'local'
    evaluation, _ = load_cases(path)
    registry = ServiceRegistry()
    rows, latencies = [], []
    for case in evaluation['cases']:
        started = time.perf_counter()
        error = None
        try:
            result = registry.explain(case['text'], case.get('question'))
        except Exception as exc:
            result = None
            error = type(exc).__name__
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)
        score = evaluate_response(result)
        rows.append({'case_id': case['case_id'], 'use_case': case['use_case'], 'expected_abstain': case['expected_abstain'], **score, 'provider_error': error})
    completed = [row for row in rows if row['provider_error'] is None]
    citation_scored = [row for row in completed if row['citation_contract_valid'] is not None]
    claim_count = sum(row['claim_count'] or 0 for row in completed)
    unsupported_claim_count = sum(row['structurally_unsupported_claim_count'] or 0 for row in completed)
    error_count = len(rows) - len(completed)
    report.update({
        'status': 'completed' if not error_count else 'completed_with_provider_errors',
        'metrics': {
            'case_count_run': len(rows),
            'successful_case_count': len(completed),
            'provider_error_count': error_count,
            'successful_case_rate': len(completed) / len(rows) if rows else None,
            'citation_scored_case_count': len(citation_scored),
            'citation_contract_validity_rate': float(np.mean([row['citation_contract_valid'] for row in citation_scored])) if citation_scored else None,
            'claim_count': claim_count,
            'structurally_unsupported_claim_count': unsupported_claim_count,
            'structurally_unsupported_claim_rate': unsupported_claim_count / claim_count if claim_count else None,
            'citation_correctness': None,
            'citation_completeness': None,
            'unsupported_claim_rate': None,
            'abstention_correctness': float(np.mean([row['actual_abstain'] == row['expected_abstain'] for row in completed])) if completed else None,
            'provider_error_rate': error_count / len(rows) if rows else None,
            'latency_p50_ms': float(np.percentile(latencies, 50)),
            'latency_p95_ms': float(np.percentile(latencies, 95)),
            'answer_relevance': None,
            'human_review_required': True,
            'scope': 'Automated metrics measure response availability, abstention labels, and citation structure only; semantic correctness requires human review.',
        },
        'cases': rows,
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Preflight or explicitly authorize a live-provider RAG evaluation.')
    parser.add_argument('--evaluation', default='data/evaluation/rag_live_queries.json')
    parser.add_argument('--config', default='configs/rag.yaml')
    parser.add_argument('--output', default='data/evaluation/phase6_live_evaluation_status.json')
    parser.add_argument('--authorize-live-provider', action='store_true', help='May incur provider cost; never enabled by default.')
    args = parser.parse_args(argv)
    report = run_live(args.evaluation, args.config) if args.authorize_live_provider else preflight(args.evaluation, args.config)
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ('status', 'case_count', 'evaluation_set_hash', 'provider', 'model')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
