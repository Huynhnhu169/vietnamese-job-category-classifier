from __future__ import annotations

import math
import platform

import numpy as np
import pandas as pd

from src.reranking.core import CrossEncoderReranker, RerankedJobRetriever
from src.retrieval.core import SearchFilters
from src.retrieval.evaluation import evaluate_retriever, load_evaluation_set
from src.utils import project_path, write_json


def _dcg(grades: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))


def evaluate_reranker(wrapper: RerankedJobRetriever, evaluation: dict, ks=(1, 5, 10), repeats: int = 3) -> tuple[dict, list[dict]]:
    maximum_k = max(ks)
    first = evaluation["queries"][0]
    wrapper.search(first["text"], maximum_k, SearchFilters(**first.get("filters", {})))
    if wrapper.reranker: wrapper.reranker.clear_cache()
    rows, retrieval_times, rerank_times, total_times = [], [], [], []
    for query in evaluation["queries"]:
        response = None
        for _ in range(max(1, repeats)):
            if wrapper.reranker: wrapper.reranker.clear_cache()
            response = wrapper.search(query["text"], maximum_k, SearchFilters(**query.get("filters", {})))
            retrieval_times.append(response.retrieval_latency_ms); rerank_times.append(response.reranking_latency_ms); total_times.append(response.total_latency_ms)
        returned = [result.document_id for result in response.results]
        relevance = {doc_id: int(grade) for doc_id, grade in query["relevance"].items()}; relevant = set(relevance)
        first_rank = next((rank for rank, doc_id in enumerate(returned, 1) if doc_id in relevant), None)
        row = {"query_id": query["query_id"], "query_type": query["query_type"], "returned_ids": returned, "reciprocal_rank": 0.0 if first_rank is None else 1.0 / first_rank}
        for k in ks:
            top = returned[:k]; hits = len(relevant.intersection(top)); observed = [relevance.get(doc_id, 0) for doc_id in top]; ideal = sorted(relevance.values(), reverse=True)[:k]
            row[f"recall@{k}"] = hits / len(relevant); row[f"hit_rate@{k}"] = float(hits > 0); row[f"ndcg@{k}"] = _dcg(observed) / _dcg(ideal) if ideal else 0.0
        rows.append(row)
    metrics = {"method": "hybrid_rerank", "query_count": len(rows), "latency_repeats": repeats}
    for name in [f"{metric}@{k}" for metric in ("recall", "hit_rate", "ndcg") for k in ks]: metrics[name] = float(np.mean([row[name] for row in rows]))
    metrics["mrr"] = float(np.mean([row["reciprocal_rank"] for row in rows]))
    for name, values in (("retrieval", retrieval_times), ("reranking", rerank_times), ("total", total_times)):
        metrics[f"{name}_latency_p50_ms"] = float(np.percentile(values, 50)); metrics[f"{name}_latency_p95_ms"] = float(np.percentile(values, 95))
    metrics["throughput_queries_per_second"] = 1000.0 / float(np.mean(total_times))
    return metrics, rows


def benchmark_reranking(config: dict, retriever, corpus_metadata: dict, repeats: int = 3) -> dict:
    evaluation, evaluation_fingerprint = load_evaluation_set(config["retrieval"]["evaluation_path"])
    cfg = config["reranking"]
    reranker = CrossEncoderReranker(retriever.corpus, cfg["model_name"], cfg.get("model_revision"), cfg["batch_size"], cfg["max_length"], 0)
    wrapper = RerankedJobRetriever(retriever, reranker, cfg["candidate_k"], cfg["evaluation_top_k"], True)
    summaries, details = [], {}
    for method in ("bm25", "dense", "hybrid"):
        metrics, rows = evaluate_retriever(retriever, evaluation, method, repeats=repeats); summaries.append(metrics); details[method] = rows
    metrics, rows = evaluate_reranker(wrapper, evaluation, repeats=repeats); summaries.append(metrics); details["hybrid_rerank"] = rows
    comparison = [{"query_id": after["query_id"], "query_type": after["query_type"], "mrr_delta": after["reciprocal_rank"] - before["reciprocal_rank"], "ndcg@5_delta": after["ndcg@5"] - before["ndcg@5"], "recall@5_delta": after["recall@5"] - before["recall@5"]} for before, after in zip(details["hybrid"], rows)]
    summary = {"corpus_fingerprint": corpus_metadata["corpus_fingerprint"], "evaluation_fingerprint": evaluation_fingerprint, "evaluation_version": evaluation["version"], "ground_truth_modified": False, "reranker": {"model_name": cfg["model_name"], "revision": cfg.get("model_revision"), "license": cfg["license"], "weights_bytes": cfg["model_weights_bytes"], "candidate_k": cfg["candidate_k"], "batch_size": cfg["batch_size"], "max_length": cfg["max_length"]}, "runtime": {"python": platform.python_version(), "numpy": np.__version__}, "methods": summaries}
    output = project_path(cfg["benchmark_dir"]); output.mkdir(parents=True, exist_ok=True)
    write_json(output / "reranking_benchmark.json", summary); write_json(output / "reranking_per_query.json", details); write_json(output / "query_deltas.json", comparison)
    pd.DataFrame(summaries).to_csv(output / "reranking_comparison.csv", index=False, encoding="utf-8-sig")
    return summary
