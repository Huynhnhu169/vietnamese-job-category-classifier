from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.retrieval.core import BM25Index, DenseIndex, JobRetriever, SearchFilters, build_corpus, load_corpus, save_corpus
from src.retrieval.evaluation import evaluate_retriever, load_evaluation_set, save_benchmark
from src.utils import load_config, project_path, write_json


def load_retrieval_config(path: str) -> dict:
    config = load_config(path)
    parent = config.pop("extends", None)
    if parent:
        base = load_config(parent)
        for key, value in config.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict): base[key].update(value)
            else: base[key] = value
        config = base
    return config


def load_retriever(config: dict, methods=("bm25", "dense")) -> tuple[JobRetriever, dict]:
    corpus, metadata = load_corpus(config); cfg = config["retrieval"]
    bm25 = BM25Index.load(cfg["bm25_path"], corpus, metadata["corpus_fingerprint"]) if "bm25" in methods else None
    dense = DenseIndex.load(corpus, config, metadata["corpus_fingerprint"]) if "dense" in methods else None
    return JobRetriever(corpus, bm25, dense, cfg["rrf_k"], cfg["candidate_k"]), metadata


def build(config: dict, skip_dense: bool = False) -> dict:
    timings = {}; sizes = {}; cfg = config["retrieval"]
    started = time.perf_counter(); corpus, metadata = build_corpus(config); save_corpus(corpus, metadata, config)
    timings["corpus_seconds"] = time.perf_counter() - started
    started = time.perf_counter(); bm25 = BM25Index(corpus, cfg["bm25_k1"], cfg["bm25_b"]); bm25.save(cfg["bm25_path"], metadata["corpus_fingerprint"])
    timings["bm25_seconds"] = time.perf_counter() - started
    if not skip_dense:
        started = time.perf_counter(); dense = DenseIndex.build(corpus, cfg["model_name"], cfg["embedding_batch_size"], cfg["max_length"]); dense.save(config, metadata["corpus_fingerprint"])
        timings["dense_seconds"] = time.perf_counter() - started
    for key in ("corpus_path", "bm25_path", "dense_index_path", "dense_embeddings_path", "vector_mapping_path", "dense_metadata_path"):
        path = project_path(cfg[key]); sizes[key] = path.stat().st_size if path.exists() else None
    report = {**metadata, "build_time_seconds": timings, "artifact_sizes_bytes": sizes}
    write_json(project_path(cfg["benchmark_dir"]) / "index_build_report.json", report)
    return report


def build_dense(config: dict) -> dict:
    corpus, metadata = load_corpus(config); cfg = config["retrieval"]
    started = time.perf_counter()
    dense = DenseIndex.build(corpus, cfg["model_name"], cfg["embedding_batch_size"], cfg["max_length"])
    dense.save(config, metadata["corpus_fingerprint"])
    report = {
        "corpus_fingerprint": metadata["corpus_fingerprint"],
        "model_name": cfg["model_name"],
        "dense_build_seconds": time.perf_counter() - started,
        "index_bytes": project_path(cfg["dense_index_path"]).stat().st_size,
        "embedding_bytes": project_path(cfg["dense_embeddings_path"]).stat().st_size,
        "mapping_bytes": project_path(cfg["vector_mapping_path"]).stat().st_size,
    }
    write_json(project_path(cfg["benchmark_dir"]) / "dense_build_report.json", report)
    return report


def benchmark(config: dict, repeats: int = 3) -> dict:
    retriever, corpus_metadata = load_retriever(config)
    evaluation, evaluation_fingerprint = load_evaluation_set(config["retrieval"]["evaluation_path"])
    corpus_ids = set(retriever.corpus["document_id"])
    judged_ids = {doc_id for query in evaluation["queries"] for doc_id in query["relevance"]}
    missing = judged_ids - corpus_ids
    if missing: raise ValueError(f"Evaluation references {len(missing)} IDs outside the corpus")
    summaries, details = [], {}
    for method in ("bm25", "dense", "hybrid"):
        metrics, rows = evaluate_retriever(retriever, evaluation, method, repeats=repeats)
        summaries.append(metrics); details[method] = rows
    summary = {"corpus_fingerprint": corpus_metadata["corpus_fingerprint"], "evaluation_fingerprint": evaluation_fingerprint, "methods": summaries}
    output = project_path(config["retrieval"]["benchmark_dir"]); save_benchmark(output, summary, details)
    pd.DataFrame(summaries).to_csv(output / "retrieval_comparison.csv", index=False, encoding="utf-8-sig")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and evaluate leakage-safe Vietnamese job retrieval indexes")
    parser.add_argument("--config", default="configs/retrieval.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build"); build_parser.add_argument("--skip-dense", action="store_true")
    sub.add_parser("build-dense")
    search = sub.add_parser("search"); search.add_argument("query"); search.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid"); search.add_argument("--top-k", type=int, default=10)
    for field in ("category", "location", "experience", "contract_type"): search.add_argument(f"--{field.replace('_', '-')}")
    evaluation = sub.add_parser("evaluate"); evaluation.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv); config = load_retrieval_config(args.config)
    if args.command == "build": print(json.dumps(build(config, args.skip_dense), ensure_ascii=False, indent=2)); return
    if args.command == "build-dense": print(json.dumps(build_dense(config), ensure_ascii=False, indent=2)); return
    if args.command == "evaluate": print(json.dumps(benchmark(config, args.repeats), ensure_ascii=False, indent=2)); return
    methods = ("bm25",) if args.method == "bm25" else ("dense",) if args.method == "dense" else ("bm25", "dense")
    retriever, _ = load_retriever(config, methods)
    filters = SearchFilters(args.category, args.location, args.experience, args.contract_type)
    print(json.dumps(retriever.search_dicts(args.query, args.method, args.top_k, filters), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
