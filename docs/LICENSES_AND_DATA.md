# Dataset and model licensing

## Repository and demo data

Repository source code is MIT licensed. `data/sample/demo_jobs.csv` is a small,
manually authored synthetic dataset containing no real employer, applicant,
email, phone number, or source-job record. It may be used for public demos.

## VietJobs

The official experiments used `dinhieufam/VietJobs` at revision
`ea140511b77935704e93d21c2973b72f46d48902` with SHA-256
`85862b06fda4e814fe0c1d8622f173d189c92758345f77df16d1232d0c49d477`.
The Hugging Face dataset metadata did not declare a machine-readable license at
audit time (2026-08-17). Therefore the full CSV is not redistributed and users
must review the upstream dataset card/terms before running the explicit
`--accept-license` download command. The raw and processed directories are
excluded from Git and Docker contexts.

## Models

| Component | Upstream identifier | Declared license |
|---|---|---|
| PhoBERT classifier | `vinai/phobert-base` | MIT |
| Dense retriever | `intfloat/multilingual-e5-small` | MIT |
| Cross-encoder | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Apache-2.0 |

Model weights are downloaded from their upstream hosts or mounted as artifacts;
they are not committed to this repository. Users remain responsible for
checking current upstream terms and intended-use restrictions.
