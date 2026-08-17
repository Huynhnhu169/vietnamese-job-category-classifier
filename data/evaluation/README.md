# Retrieval evaluation set

`retrieval_queries.json` is a source-controlled, manually inspected set of Vietnamese job-search queries. Its relevance judgments reference stable IDs from the Phase 4 train+validation corpus fingerprint recorded in the file.

## Labeling instructions

1. Inspect title, canonical text and metadata for each candidate; do not use the dense model under evaluation to assign labels.
2. Assign grade 3 only when occupation/skills and every explicit filter match directly.
3. Assign grade 2 for a strong semantic match with a minor wording or specialization difference.
4. Assign grade 1 for a useful partial match; omit irrelevant records entirely.
5. A location, experience or contract mismatch is non-relevant when that constraint is present.
6. Keep query records outside the corpus; this set contains query text and stable relevance IDs, not copied test postings.
7. Any judgment change must increment `version`, record the reviewer/date, and produces a new evaluation fingerprint.

The initial pool was assembled by direct lexical and metadata inspection, then expanded as v1.1 by manually judging pooled top-10 candidates from BM25, dense and RRF. Retrievers proposed candidates but did not assign grades. The set covers short titles, skills, natural-language needs, location, experience and contract constraints. Twelve queries are enough for a reproducible Phase 4 seed benchmark, but confidence intervals are wide and future human reviewers should expand it.
