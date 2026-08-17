# Phase 6 end-to-end smoke latency

Observed 2026-08-17 on Windows CPU for one Vietnamese Python-backend query using
the real calibrated classifier, real Phase 4 hybrid indexes, real Phase 5
cross-encoder, and an in-process fixture generation provider:

| State | Classifier | Retrieval | Re-ranking | Fixture generation | Total |
|---|---:|---:|---:|---:|---:|
| Cold process | 1,758.3 ms | 25,731.3 ms | 7,799.2 ms | 0.4 ms | 35,313.7 ms |
| Warm, score cache cleared | 1,073.9 ms | 226.7 ms | 3,038.2 ms | 0.2 ms | 4,344.0 ms |
| Warm, score cache hit | 713.5 ms | 227.7 ms | 0.3 ms | 0.3 ms | 946.6 ms |

The grounded response passed citation validation and returned one traceable
stable source ID. These are single-query smoke observations, not p50/p95. The
fixture provider deliberately excludes network and live-LLM latency, quality,
cost, and rate limits; those remain provider-specific evaluation gaps.
