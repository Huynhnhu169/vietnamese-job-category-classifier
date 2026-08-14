# Phase 3A Colab runbook

No Transformer metrics exist yet. Completing this runbook prepares and runs Phase 3 on Colab; only a completed official artifact bundle supports fine-tuning claims.

## Before opening Colab

Upload these exact local files to `MyDrive/vietjobs-transformer/input/`:

1. `data/raw/VietJobs/VietJobs.csv` as `VietJobs.csv`.
2. `data/processed/split_manifest.csv` as `split_manifest.csv`.

Expected SHA-256:

- Dataset: `85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477`.
- Manifest: `fee85652fc77ec4723f8e8af90b7aee1da8ef0dfd29bfa9369d4da12845988cd`.

Do not upload `.env`, API keys, private applicant data, or existing joblib/checkpoint files.

## Exact notebook sequence

Open `notebooks/03_colab_transformer_training.ipynb`, select **Runtime → Change runtime type → T4 GPU**, then execute cells in order:

1. GPU check: asserts CUDA and prints `nvidia-smi`.
2. Drive mount: mounts `/content/drive` and creates `MyDrive/vietjobs-transformer`.
3. Repository setup: place/clone this repository at `/content/vietnamese-job-category-classifier`.
4. Dependency install:

   ```bash
   python -m pip install --disable-pip-version-check -r requirements-colab.txt
   ```

5. Dataset/manifest copy: copies the two uploaded input files into the ignored local paths.
6. Validation: checks both fingerprints, reconstructs canonical hashes, attaches the fixed manifest, and asserts zero overlap.
7. Smoke run:

   ```bash
   python -u -m src.train_transformer \
     --config configs/transformer_smoke.yaml \
     --smoke-test \
     --output-dir /content/drive/MyDrive/vietjobs-transformer/smoke/phobert_smoke_v1
   ```

8. Smoke verification: require `run_type=smoke` and `status=completed`. Smoke metrics are diagnostic only.
9. Official run:

   ```bash
   python -u -m src.train_transformer \
     --config configs/transformer.yaml \
     --output-dir /content/drive/MyDrive/vietjobs-transformer/official/phobert_fixed_split_v1
   ```

10. If Colab disconnects, do not restart from scratch. Run:

    ```bash
    python -u -m src.train_transformer \
      --config configs/transformer.yaml \
      --output-dir /content/drive/MyDrive/vietjobs-transformer/official/phobert_fixed_split_v1 \
      --resume-from-checkpoint
    ```

    To resume a specific checkpoint, append its full Drive path after `--resume-from-checkpoint`.

11. Evaluation/contract cell: requires official `run_metadata.status=completed` and every path in `schemas/transformer_artifact_contract.json`.
12. Bundle export: creates `MyDrive/vietjobs-transformer/phobert_fixed_split_v1.zip` without the raw dataset.

## Expected Drive paths

Smoke root:

```text
MyDrive/vietjobs-transformer/smoke/phobert_smoke_v1/
```

Official root:

```text
MyDrive/vietjobs-transformer/official/phobert_fixed_split_v1/
|-- checkpoints/checkpoint-*/
|-- model/
|   |-- config.json
|   |-- model.safetensors
|   |-- tokenizer_config.json
|   `-- tokenizer files
|-- label_mapping.json
|-- transformer_metrics.json
|-- transformer_predictions.csv
|-- transformer_confusion_matrix.png
|-- run_metadata.json
|-- resolved_config.yaml
|-- split_manifest.csv
`-- artifact_manifest.json
```

Bundle:

```text
MyDrive/vietjobs-transformer/phobert_fixed_split_v1.zip
```

## Files to return after Colab finishes

Send back:

- `phobert_fixed_split_v1.zip`.
- `run_metadata.json` separately for quick audit.
- `transformer_metrics.json` separately.
- Colab runtime log or exported notebook with outputs.
- The exact checkpoint path used if the run resumed.
- Any error traceback if `status` is not `completed`.

Do not send or commit the raw VietJobs CSV, Drive credentials, secrets, or unrelated Drive content.
