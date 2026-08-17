# Phase 5 observed results

Official local benchmark: 2026-08-17, Windows CPU, evaluation v1.1, 12 queries,
three uncached timed repetitions. Source artifacts are generated under
`outputs/retrieval/reranking/` and excluded from version control by repository
artifact policy.

| Method | MRR | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | latency p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7181 | 0.3153 | 0.4101 | 0.4759 | 0.4832 | 7.6 / 66.8 |
| Dense | 0.6972 | 0.3185 | 0.5161 | 0.4628 | 0.5060 | 40.3 / 144.2 |
| Hybrid | 0.6676 | 0.3573 | 0.5312 | 0.4618 | 0.5316 | 93.2 / 196.9 |
| Hybrid + cross-encoder | 0.6508 | 0.3567 | 0.5315 | 0.5320 | 0.5462 | 1379.0 / 1536.7 |

Conclusion: the reranker materially improves graded top-rank ordering but loses
MRR/Hit Rate@5 and adds substantial CPU latency. Keep hybrid as default and make
the reranker opt-in. These are Phase 5 corrected observed metrics, not legacy
classifier, Transformer, RAG, or LangChain claims.
