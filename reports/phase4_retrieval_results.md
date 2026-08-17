# Phase 4 retrieval result audit

Audit date: 2026-08-17.

## Corpus and indexes

- Corpus: 30,483 unique stable-ID documents: train 26,673 and validation 3,810.
- Forbidden fixed-test documents in corpus: 0 of 7,623.
- Corpus fingerprint: `ab01461de280c703f92b026ea0f7200451eb3614f6b7b0633ec364592ed6ad43`.
- Stable ID: `vietjobs:` plus the first 24 hex characters of the Phase 1 canonical-text SHA-256; uniqueness is asserted.
- Metadata: category, location, experience, contract type, salary and valid structured salary fields.
- Dense: `intfloat/multilingual-e5-small`, 128-token passages, 384 normalized dimensions, FAISS `IndexFlatIP` cosine-equivalent search.
- Sparse: Unicode BM25 (`k1=1.5`, `b=0.75`) persisted as CSR NPZ plus JSON vocabulary/fingerprint metadata.
- Hybrid: Reciprocal Rank Fusion, `rrf_k=60`, top-100 candidates per retriever.

Vector mapping exactly matches corpus order and FAISS reports 30,483 vectors. Generated artifacts are ignored by Git.

## Evaluation provenance

Evaluation v1.1 has 12 Vietnamese queries spanning short titles, skills, natural-language descriptions, location, experience and contract constraints. Relevance uses grades 1-3. Initial judgments were direct stable-record inspection; v1.1 manually reviewed the pooled top-10 from all three retrievers to reduce unjudged-relevant bias. No evaluated model assigned grades.

Evaluation fingerprint: `187407c72086a0896bfcc2a315e7011090740ef9113bb94c8bedb428827f3740`.

## Observed benchmark

Latency is local CPU wall time after warm-up, five repetitions per query. It includes query encoding/search but excludes index/model loading.

| Retriever | R@1 | R@5 | R@10 | Hit@1 | Hit@5 | Hit@10 | MRR | NDCG@5 | NDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.0833 | 0.3153 | 0.4101 | 0.5833 | 1.0000 | 1.0000 | **0.7181** | **0.4759** | 0.4832 | **16.4** | **165.3** |
| Dense | **0.0903** | 0.3185 | 0.5161 | 0.5833 | 0.7500 | 1.0000 | 0.6972 | 0.4628 | 0.5060 | 74.5 | 204.3 |
| Hybrid RRF | 0.0863 | **0.3573** | **0.5312** | 0.5000 | 0.9167 | 1.0000 | 0.6676 | 0.4618 | **0.5316** | 142.5 | 390.1 |

Hybrid is best for Recall@5/10 and NDCG@10. BM25 is best for MRR, NDCG@5 and latency. Hybrid is not a universal winner: its p50 is roughly 8.7 times BM25 and its MRR is lower. Recommended configuration is hybrid for broad similar-job evidence at top 10, with BM25 retained for latency-sensitive title search.

## Build time, disk and memory

| Artifact/component | Observed value |
|---|---:|
| Corpus build | 378.32 s |
| BM25 build | 25.45 s |
| Dense build, local CPU | 2,267.30 s |
| Corpus CSV | 68,029,489 bytes |
| BM25 NPZ + metadata | 8,141,117 bytes |
| BM25 CSR runtime arrays | 35,401,432 bytes |
| Dense FAISS index | 46,821,933 bytes |
| Dense embedding matrix | 46,822,016 bytes |
| Vector mapping | 1,219,323 bytes |
| Dense vectors per resident copy | 46,821,888 bytes |

Filtered dense retrieval scans the eligible memory-mapped embedding subset before ranking so filters are guaranteed. Unfiltered dense retrieval uses FAISS directly.

## Failure examples and limitations

- Marketing-intern query: all systems retrieve some relevant jobs, but Recall@10 is only 0.25 because the judged relevant pool contains many near-duplicate specializations and top ranks include less-direct internships.
- Java/Spring Boot with two-year constraint: hybrid returns clearly relevant Java jobs but only one of the three originally judged IDs in the top 10, illustrating interchangeable postings and remaining judgment incompleteness.
- Logistics natural-language query: hybrid Recall@10 is 0.3333; broad logistics sales, transport and document-processing roles compete.
- The 12-query seed set is small and pooled against the evaluated systems, so confidence intervals are wide and it may still have judgment gaps.
- Truncating passages to 128 tokens makes full local builds feasible but may omit useful details late in long descriptions.
- Location/experience fields are free text and substring filters; they are not geographic or numeric range parsers.

No cross-encoder re-ranking, LangChain or RAG generation is implemented or claimed.

## Exit criteria

- PASS: dense multilingual-e5/FAISS, Unicode BM25 and hybrid RRF build, persist, load and search.
- PASS: every result contains stable/source IDs, method-specific score, title, category and metadata.
- PASS: evaluation v1.1 exists with graded relevance, provenance and labeling instructions.
- PASS: Recall@1/5/10, Hit Rate@K, MRR, NDCG@K and warm p50/p95 latency are measured.
- PASS: index build times, disk sizes and runtime vector/CSR memory are recorded.
- PASS: category, location, experience and contract-type filtering is implemented and tested.
- PASS: fixed-test leakage is forbidden by configuration, corpus construction and tests.
- PASS: reusable internal retriever API, JSON CLI and output schema exist.
- PASS: architecture, rebuild, evaluation, license and privacy limitations are documented.

## Supported CV claim

Built and evaluated Vietnamese semantic job search over 30,483 deduplicated postings using multilingual-e5 embeddings, FAISS, Unicode BM25, metadata filtering and Reciprocal Rank Fusion, with stable document IDs and a versioned relevance benchmark measuring Recall@K, MRR, NDCG@K and latency.
