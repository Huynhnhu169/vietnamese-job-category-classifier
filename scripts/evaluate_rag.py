import argparse
import json

from src.generation.evaluation import run_evaluation

parser = argparse.ArgumentParser(description="Run provider-independent fixture validator evaluation; this never calls a live provider.")
parser.add_argument("--evaluation", default="data/evaluation/rag_queries.json")
parser.add_argument("--output-dir", default="outputs/rag/evaluation")
args = parser.parse_args()
print(json.dumps(run_evaluation(args.evaluation, args.output_dir), ensure_ascii=False, indent=2))
