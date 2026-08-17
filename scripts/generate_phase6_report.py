from __future__ import annotations

import argparse
import json

from src.utils import project_path


def render(fixture: dict, live: dict) -> str:
    if fixture.get('artifact_type') != 'fixture_validator_evaluation':
        raise ValueError('Expected fixture_validator_evaluation artifact')
    metrics = fixture['metrics']
    live_metrics = live.get('metrics')
    lines = [
        '# Phase 6 grounded RAG verification',
        '',
        'This report is generated from evaluation artifacts; do not edit metric values by hand.',
        '',
        '## Fixture validator evaluation',
        '',
        f"- Cases: {metrics['case_count']}.",
        f"- Guardrail decision accuracy: {metrics['guardrail_decision_accuracy']:.4f}.",
        f"- Citation correctness within accepted fixtures: {metrics['citation_correctness']:.4f}.",
        f"- Unsupported-claim rate after fixture validation: {metrics['unsupported_claim_rate_after_validation']:.4f}.",
        f"- Abstention correctness: {metrics['abstention_correctness']:.4f}.",
        f"- Validator latency p50/p95: {metrics['validation_latency_p50_ms']:.4f}/{metrics['validation_latency_p95_ms']:.4f} ms.",
        '',
        'These metrics cover deterministic fixtures only; they are not live-provider quality or a production hallucination rate.',
        '',
        '## Live-provider evaluation',
        '',
        f"- Status: {live['status']}.",
        f"- Sanitized cases available: {live['case_count']}.",
        f"- Provider/model: {live['provider']} / {live['model']}.",
    ]
    if live_metrics and 'successful_case_count' in live_metrics:
        lines.extend([
            '- Cases run: {}.'.format(live_metrics['case_count_run']),
            '- Successful cases: {}/{}.'.format(live_metrics['successful_case_count'], live_metrics['case_count_run']),
            '- Citation-contract validity on applicable successful cases: {} ({} scored cases).'.format(live_metrics['citation_contract_validity_rate'], live_metrics['citation_scored_case_count']),
            '- Structurally unsupported claims: {}/{}.'.format(live_metrics['structurally_unsupported_claim_count'], live_metrics['claim_count']),
            '- Abstention correctness: {}.'.format(live_metrics['abstention_correctness']),
            '- Provider error rate: {}.'.format(live_metrics['provider_error_rate']),
            '- End-to-end latency p50/p95: {:.1f}/{:.1f} ms.'.format(live_metrics['latency_p50_ms'], live_metrics['latency_p95_ms']),
            '- Citation correctness, citation completeness, unsupported-claim rate, and answer relevance remain pending human review.' if live_metrics.get('human_review_required') else '',
        ])
    elif live_metrics:
        lines.extend([
            f"- Cases run: {live_metrics['case_count_run']}.",
            f"- Citation correctness: {live_metrics['citation_correctness']}.",
            f"- Citation completeness: {live_metrics['citation_completeness']}.",
            f"- Unsupported-claim rate: {live_metrics['unsupported_claim_rate']}.",
            f"- Abstention correctness: {live_metrics['abstention_correctness']}.",
            f"- Provider error rate: {live_metrics['provider_error_rate']}.",
            f"- End-to-end latency p50/p95: {live_metrics['latency_p50_ms']:.1f}/{live_metrics['latency_p95_ms']:.1f} ms.",
            '- Answer relevance remains pending human review.' if live_metrics.get('human_review_required') else '',
        ])
    else:
        lines.append('- No live metrics exist. Phase 6 remains CONDITIONAL/BLOCKED until an explicitly authorized run completes and is reviewed.')
    lines.extend(['', 'LangChain is not implemented or claimed.', ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', default='outputs/rag/evaluation/fixture_validator_evaluation.json')
    parser.add_argument('--live', default='data/evaluation/phase6_live_evaluation_status.json')
    parser.add_argument('--output', default='outputs/evaluation/phase6_rag_results.md')
    args = parser.parse_args(argv)
    fixture = json.loads(project_path(args.fixture).read_text(encoding='utf-8'))
    live = json.loads(project_path(args.live).read_text(encoding='utf-8'))
    target = project_path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(fixture, live), encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
