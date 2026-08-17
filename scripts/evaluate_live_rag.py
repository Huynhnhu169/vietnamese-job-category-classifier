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
        citations_valid = bool(result is not None and all(claim.get('source_ids') for claim in result.get('factual_claims', [])))
        unsupported = bool(result is not None and result.get('factual_claims') and not citations_valid)
        rows.append({'case_id': case['case_id'], 'use_case': case['use_case'], 'expected_abstain': case['expected_abstain'], 'actual_abstain': None if result is None else result['insufficient_evidence'], 'citation_contract_valid': citations_valid, 'unsupported_claim': unsupported, 'provider_error': error})
    completed = [row for row in rows if row['provider_error'] is None]
    report.update({
        'status': 'completed',
        'metrics': {
            'case_count_run': len(rows),
            'citation_correctness': float(np.mean([row['citation_contract_valid'] for row in completed])) if completed else None,
            'citation_completeness': float(np.mean([row['citation_contract_valid'] for row in completed])) if completed else None,
            'unsupported_claim_rate': float(np.mean([row['unsupported_claim'] for row in completed])) if completed else None,
            'abstention_correctness': float(np.mean([row['actual_abstain'] == row['expected_abstain'] for row in completed])) if completed else None,
            'provider_error_rate': float(np.mean([row['provider_error'] is not None for row in rows])),
            'latency_p50_ms': float(np.percentile(latencies, 50)),
            'latency_p95_ms': float(np.percentile(latencies, 95)),
            'answer_relevance': None,
            'human_review_required': True,
        },
        'cases': rows,
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Preflight or explicitly authorize a live-provider RAG evaluation.')
    parser.add_argument('--evaluation', default='data/evaluation/rag_live_queries.json')
    parser.add_argument('--config', default='configs/rag.yaml')
    parser.add_argument('--output', default='reports/phase6_live_evaluation_status.json')
    parser.add_argument('--authorize-live-provider', action='store_true', help='May incur provider cost; never enabled by default.')
    args = parser.parse_args(argv)
    report = run_live(args.evaluation, args.config) if args.authorize_live_provider else preflight(args.evaluation, args.config)
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ('status', 'case_count', 'evaluation_set_hash', 'provider', 'model')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
