from __future__ import annotations

import argparse
import json
import sys

from src.generation.core import GroundedInsightsPipeline
from src.generation.providers import ProviderError, provider_from_environment
from src.predict import classify_classical
from src.reranking_cli import create_wrapper, load_reranking_config


def create_pipeline(config: dict, provider=None) -> GroundedInsightsPipeline:
    wrapper, _ = create_wrapper(config)
    return GroundedInsightsPipeline(classify_classical, wrapper, provider or provider_from_environment(config["rag"]), config["rag"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Grounded RAG-assisted Vietnamese career insights")
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--text", required=True)
    parser.add_argument("--question")
    args = parser.parse_args(argv)
    try:
        payload = create_pipeline(load_reranking_config(args.config)).run(args.text, args.question)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    except (FileNotFoundError, ImportError, ProviderError, RuntimeError, ValueError) as error:
        print(json.dumps({"error": str(error), "insufficient_evidence": True}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__": main()
