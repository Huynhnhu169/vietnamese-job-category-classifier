from __future__ import annotations

import argparse
import json

from src.reranking.core import CrossEncoderReranker, RerankedJobRetriever
from src.reranking.evaluation import benchmark_reranking
from src.retrieval.core import SearchFilters
from src.retrieval_cli import load_retriever
from src.utils import load_config


def load_reranking_config(path: str) -> dict:
    config = load_config(path)
    parent = config.pop("extends", None)
    if not parent:
        return config
    base = load_reranking_config(parent)
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


def create_wrapper(config: dict) -> tuple[RerankedJobRetriever, dict]:
    retriever, metadata = load_retriever(config)
    cfg = config["reranking"]
    reranker = CrossEncoderReranker(retriever.corpus, cfg["model_name"], cfg.get("model_revision"), cfg["batch_size"], cfg["max_length"], cfg.get("cache_size", 0)) if cfg.get("enabled", True) else None
    return RerankedJobRetriever(retriever, reranker, cfg["candidate_k"], cfg["default_top_k"], cfg.get("enabled", True)), metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cross-encoder re-ranking for hybrid Vietnamese job retrieval")
    parser.add_argument("--config", default="configs/reranking.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search"); search.add_argument("query"); search.add_argument("--top-k", type=int); search.add_argument("--no-rerank", action="store_true")
    for field in ("category", "location", "experience", "contract_type"): search.add_argument(f"--{field.replace('_', '-')}")
    evaluation = sub.add_parser("evaluate"); evaluation.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv); config = load_reranking_config(args.config)
    wrapper, metadata = create_wrapper(config)
    if args.command == "evaluate":
        print(json.dumps(benchmark_reranking(config, wrapper.retriever, metadata, args.repeats), ensure_ascii=False, indent=2)); return
    filters = SearchFilters(args.category, args.location, args.experience, args.contract_type)
    print(json.dumps(wrapper.search(args.query, args.top_k, filters, enabled=not args.no_rerank).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
