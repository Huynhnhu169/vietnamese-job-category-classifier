# Dataset setup

This repository ships only with `sample_jobs.csv`, a synthetic, sanitized demo dataset. It is intentionally small and is not VietJobs.

To train with VietJobs, obtain the dataset from [VinNLP/VietJobs](https://github.com/VinNLP/VietJobs) or the Hugging Face dataset `dinhieufam/VietJobs`, following the source licence and terms. Place a local CSV, JSON, or JSONL export at `data/raw/vietjobs.csv` (or update `data.raw_path` in `configs/default.yaml`).

`data/raw/` is ignored by Git; do not commit the full dataset.

