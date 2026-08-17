from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from src.retrieval.core import JobRetriever, SearchFilters
from src.utils import project_path, write_json


def load_evaluation_set(path: str | Path) -> tuple[dict, str]:
    target = project_path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("status") != "reviewed":
        raise ValueError("Retrieval evaluation set must have status=reviewed")
    queries = payload.get("queries", [])
    if not queries:
        raise ValueError("Retrieval evaluation set is empty")
    ids = [query["query_id"] for query in queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate retrieval query IDs")
    for query in queries:
        if not query.get("text", "").strip() or not query.get("relevance"):
            raise ValueError(f"Query {query.get('query_id')} needs text and relevance judgments")
        if any(int(grade) <= 0 for grade in query["relevance"].values()):
            raise ValueError("Relevance grades must be positive integers")
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, hashlib.sha256(canonical).hexdigest()


def _dcg(grades: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))


def evaluate_retriever(retriever: JobRetriever, evaluation: dict, method: str, ks=(1, 5, 10), repeats: int = 3) -> tuple[dict, list[dict]]:
    maximum_k = max(ks)
    per_query = []
    latencies = []
    first_query = evaluation["queries"][0]
    retriever.search(first_query["text"], method=method, top_k=maximum_k, filters=SearchFilters(**first_query.get("filters", {})))
    for query in evaluation["queries"]:
        filters = SearchFilters(**query.get("filters", {}))
        results = None
        for _ in range(max(1, repeats)):
            started = time.perf_counter()
            results = retriever.search(query["text"], method=method, top_k=maximum_k, filters=filters)
            latencies.append((time.perf_counter() - started) * 1000)
        returned = [result.document_id for result in results or []]
        relevance = {doc_id: int(grade) for doc_id, grade in query["relevance"].items()}
        relevant = set(relevance)
        row = {"query_id": query["query_id"], "query_type": query["query_type"], "returned_ids": returned}
        first = next((rank for rank, doc_id in enumerate(returned, 1) if doc_id in relevant), None)
        row["reciprocal_rank"] = 0.0 if first is None else 1.0 / first
        for k in ks:
            top = returned[:k]
            hits = len(relevant.intersection(top))
            row[f"recall@{k}"] = hits / len(relevant)
            row[f"hit_rate@{k}"] = float(hits > 0)
            observed = [relevance.get(doc_id, 0) for doc_id in top]
            ideal = sorted(relevance.values(), reverse=True)[:k]
            row[f"ndcg@{k}"] = _dcg(observed) / _dcg(ideal) if ideal else 0.0
        per_query.append(row)
    metrics = {"method": method, "query_count": len(per_query), "latency_repeats": repeats}
    for name in [f"{metric}@{k}" for metric in ("recall", "hit_rate", "ndcg") for k in ks]:
        metrics[name] = float(np.mean([row[name] for row in per_query]))
    metrics["mrr"] = float(np.mean([row["reciprocal_rank"] for row in per_query]))
    metrics["latency_p50_ms"] = float(np.percentile(latencies, 50))
    metrics["latency_p95_ms"] = float(np.percentile(latencies, 95))
    return metrics, per_query


def save_benchmark(output_dir: str | Path, summary: dict, per_query: list[dict]) -> None:
    directory = project_path(output_dir); directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "retrieval_benchmark.json", summary)
    write_json(directory / "retrieval_per_query.json", per_query)
