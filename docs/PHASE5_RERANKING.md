# Phase 5 — Cross-Encoder Re-ranking

## Design

The Phase 4 evaluation set remains version `1.1` with fingerprint
`187407c72086a0896bfcc2a315e7011090740ef9113bb94c8bedb428827f3740`.
It was not edited after inspecting re-ranker output. The corpus fingerprint is
`ab01461de280c703f92b026ea0f7200451eb3614f6b7b0633ec364592ed6ad43`.

```text
query + filters
      |
      v
BM25 + multilingual-e5-small --RRF(k=60)--> top 20 candidates
                                                |
                          query/document pairs, batch=16
                                                |
                                                v
                   mMARCO multilingual CrossEncoder --> sorted top 5
```

The selected model is `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, pinned to
revision `1427fd652930e4ba29e8149678df786c240d8825`. Its model card identifies it
as a Sentence Transformers text-ranking CrossEncoder trained on multilingual
mMARCO, including Vietnamese. The license is Apache-2.0. The safetensors file is
470,592,698 bytes (448.8 MiB). This is a query-document pair classifier, not the
Phase 4 embedding bi-encoder. Local inference is CPU-only in the observed run;
VRAM was therefore not applicable. Process RSS was not measured because the
current pinned environment does not include a process-memory profiler.

## Configuration and commands

Configuration is in `configs/reranking.yaml`: hybrid candidate pool 20,
product output 5, evaluation output 10, batch size 16, max sequence length 256,
and an in-process LRU score cache. Benchmarking disables that score cache before
every timed query. Metadata filters are applied by Phase 4 retrieval before
re-ranking.

```powershell
$env:USE_TF='0'
$env:USE_FLAX='0'
$env:TRANSFORMERS_NO_TF='1'
python -m src.reranking_cli --config configs/reranking.yaml search "kỹ sư Python backend" --top-k 5
python -m src.reranking_cli --config configs/reranking.yaml search "kỹ sư Python backend" --top-k 5 --no-rerank
python -m src.reranking_cli --config configs/reranking.yaml evaluate --repeats 3
streamlit run app_reranking.py
```

The response always keeps `retrieval_score`/`retrieval_score_type` separate
from `cross_encoder_score`. These values are not on the same scale. It also
reports retrieval, re-ranking, and total latency independently.

## Observed benchmark (2026-08-17, Windows CPU, 12 reviewed queries)

| Method | Recall@1 | Recall@5 | Recall@10 | MRR | NDCG@5 | NDCG@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.0833 | 0.3153 | 0.4101 | **0.7181** | 0.4759 | 0.4832 | **7.6** | **66.8** |
| Dense | **0.0903** | 0.3185 | 0.5161 | 0.6972 | 0.4628 | 0.5060 | 40.3 | 144.2 |
| Hybrid RRF | 0.0863 | **0.3573** | 0.5312 | 0.6676 | 0.4618 | 0.5316 | 93.2 | 196.9 |
| Hybrid + re-rank | 0.0833 | 0.3567 | **0.5315** | 0.6508 | **0.5320** | **0.5462** | 1379.0 | 1536.7 |

For the re-ranked method, p50 breakdown was 73.3 ms retrieval + 1250.1 ms
cross-encoder = 1379.0 ms total; p95 was 206.8 + 1415.3 = 1536.7 ms. Observed
throughput was 0.718 query/s. Timing used three uncached repetitions.

Relative to hybrid, re-ranking improved NDCG@5 by 0.0702 (15.2% relative) and
NDCG@10 by 0.0146, while MRR fell by 0.0168, Hit Rate@5 fell from 0.9167 to
0.7500, and p50 latency increased by about 1.286 seconds (14.8x total latency).
It is therefore not uniformly better.

Examples: q03 (short sales title) gained +0.5583 NDCG@5 and +0.5000 MRR; q08
(PLC/automation skills) gained +0.7905 NDCG@5 and +0.8000 MRR. q05 (digital
marketing skills) lost -0.2867 NDCG@5, q06 (natural-language logistics) lost
-0.2272 NDCG@5 and -0.2000 MRR, and q09 (location-constrained HR) lost -0.6667
MRR. With only 12 queries, query-type/category slices are illustrative rather
than statistically reliable.

## Recommendation and limitations

Use fast hybrid retrieval as the default product mode. Offer cross-encoder
re-ranking as an explicit high-quality mode when ranking gain at the top is more
important than roughly 1.3 seconds of extra CPU latency. BM25 remains the best
low-latency option and has the best observed MRR.

The evaluation set is small and pooled from Phase 4 systems; judgments are not
exhaustive. The model was trained on translated web-passage ranking data rather
than Vietnamese job-specific relevance. Long candidate text is truncated at
256 tokens. CPU RAM/peak RSS was not instrumented, no GPU benchmark was run,
and the model artifact is downloaded to the Hugging Face cache rather than
committed. Phase 5 does not implement RAG or LangChain.
