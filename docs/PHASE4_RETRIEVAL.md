# Phase 4 semantic and hybrid retrieval

## Architecture

```text
VietJobs CSV + Phase 1 fixed manifest
                 |
        quality policy + stable IDs
                 |
      train + validation corpus only
        /                       \
Unicode BM25 CSR            multilingual-e5-small
 sparse index               normalized embeddings
        \                       /
          Reciprocal Rank Fusion
                    |
     metadata filters + traceable results
                    |
       fixed reviewed query relevance set
                    |
 Recall / Hit Rate / MRR / NDCG / latency
```

The test split is excluded from the 30,483-document corpus. Evaluation queries are independently written search needs with manually inspected stable relevance IDs; no test posting is copied into the query set. Corpus records follow the Phase 1 duplicate/conflict policy.

## Retrieval methods

- Dense: `intfloat/multilingual-e5-small`, chosen over LaBSE because it is substantially smaller and defines explicit `query:`/`passage:` prefixes. Inputs are capped at 128 tokens for feasible local full-corpus builds; title and skills occur first in the weighted canonical text. Vectors are L2-normalized and searched with FAISS `IndexFlatIP`, making inner product equivalent to cosine similarity.
- Sparse: BM25 with NFC/case-folded Unicode tokenization that retains Vietnamese letters and technical tokens such as `C++`, `.NET`, `C#` and `Node.js`. Term frequencies are persisted as safe SciPy CSR NPZ plus JSON metadata; no pickle is loaded.
- Hybrid: Reciprocal Rank Fusion with configurable `rrf_k` and candidate depth. RRF is used because BM25 and cosine scores are not directly comparable.

BM25 filters documents before scoring. Dense search uses FAISS for unfiltered queries and exact cosine search over the eligible embedding subset when filters are present. This pre-filter behavior guarantees the requested category/location/experience/contract constraint, at the cost of a NumPy subset scan for filtered dense queries.

Scores are intentionally method-specific: `bm25`, `cosine`, and `rrf`. They must not be compared as if they shared one calibrated scale.

## Build and search

On Windows shells that do not default to UTF-8:

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.retrieval_cli --config configs/retrieval.yaml build --skip-dense
.\.venv\Scripts\python.exe -m src.retrieval_cli --config configs/retrieval.yaml build-dense
.\.venv\Scripts\python.exe -m src.retrieval_cli --config configs/retrieval.yaml evaluate --repeats 5
```

Example searches:

```powershell
.\.venv\Scripts\python.exe -m src.retrieval_cli search "kỹ sư AI Python" --method hybrid --top-k 5
.\.venv\Scripts\python.exe -m src.retrieval_cli search "Java developer" --method dense --location "hà nội" --experience "2 năm"
.\.venv\Scripts\python.exe -m src.retrieval_cli search "thực tập marketing" --method bm25 --contract-type "Thực tập"
```

All generated corpus/index/benchmark artifacts are written under `outputs/retrieval/` and excluded from Git. Rebuild refuses fingerprint or vector-position mapping mismatches.

## Evaluation set

`data/evaluation/retrieval_queries.json` contains 12 reviewed seed queries covering short titles, skills, natural language, location, experience and contract constraints. Grades are 3 (direct match), 2 (strong match) and 1 (partial useful match). Labeling instructions and provenance are in `data/evaluation/README.md`.

The seed set is intentionally committed because it contains only query text and stable IDs, not raw job descriptions. It is small, so metric variance and judgment incompleteness are important limitations; future changes require versioning and a new fingerprint.

## Observed benchmark

Corpus fingerprint: `ab01461de280c703f92b026ea0f7200451eb3614f6b7b0633ec364592ed6ad43`. Evaluation v1.1 fingerprint: `187407c72086a0896bfcc2a315e7011090740ef9113bb94c8bedb428827f3740`.

| Retriever | Recall@5 | Recall@10 | MRR | NDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.3153 | 0.4101 | 0.7181 | 0.4832 | 16.4 | 165.3 |
| Dense e5-small | 0.3185 | 0.5161 | 0.6972 | 0.5060 | 74.5 | 204.3 |
| Hybrid RRF | 0.3573 | 0.5312 | 0.6676 | 0.5316 | 142.5 | 390.1 |

Hybrid leads Recall@5/10 and NDCG@10, while BM25 leads MRR and latency. Select hybrid for breadth, BM25 for fast first-result-oriented search, and dense for a middle latency/semantic-recall tradeoff.

## Data, license, and privacy

VietJobs remains local and must be obtained under its source license/terms. Do not commit the raw CSV, materialized corpus, embeddings or indexes. Metadata may contain salary/location fields from public job postings; these fields can be missing, stale or malformed and are displayed as source metadata rather than verified facts. Do not add applicant CVs, emails, phone numbers, API keys or private records to the corpus.

Phase 4 implements first-stage retrieval only. It does not implement cross-encoder re-ranking, LangChain or RAG generation.
