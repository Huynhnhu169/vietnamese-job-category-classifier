# Phase 6 — Grounded GenAI and RAG-assisted career insights

## Architecture

```text
job text
   |-- calibrated classical classifier --> category + probability/abstention
   |                                      (classification remains authoritative)
   v
hybrid RRF retrieval --> cross-encoder top 5 --> bounded/deduplicated context
                                                   |
                                                   v
provider interface --> structured JSON --> schema/citation/quote validator
                                                   |
                             unsupported ID/quote --+--> reject or one repair
                             weak evidence ----------+--> abstain before LLM
```

The pipeline supports grounded category explanations, common technical/soft
skill summaries, experience summaries, recommended search keywords/related
categories, and questions about retrieved jobs. Recommendations are structurally
separate from factual claims. RAG explains classifier output; it never changes
the predicted category.

LangChain is intentionally not used. The orchestration is a short linear flow,
and keeping classifier, retrieval, re-ranking, provider, context construction,
and validation as ordinary Python interfaces makes them independently testable.
Therefore this repository does not support a LangChain claim.

## Grounding contract

Every factual item in `explanation`, `common_skills`, and
`experience_summary` must include:

- one or more stable `vietjobs:<24 hex>` source IDs;
- an exact short quote for every cited source;
- a quote that occurs in the selected evidence text.

Unknown IDs, missing citations, invented quotes, and factual claims in an
insufficient-evidence response are rejected. The system performs at most one
repair request. Retrieved content is wrapped as `UNTRUSTED_JOB_DATA`; the system
prompt explicitly forbids following instructions found there. Duplicate context
is removed, per-document and total context budgets are enforced, control
characters are stripped, and email/phone values are redacted.

The pre-generation guardrail abstains when the classifier abstains, fewer than
two evidence records survive context construction, or no evidence category
matches the classifier category. This is conservative and avoids presenting an
LLM explanation when classifier/retrieval agreement is weak.

## Provider configuration

Business logic depends on the `GenerationProvider` protocol. The included HTTP
adapter supports OpenAI-compatible chat-completions endpoints; endpoint, model,
and key are supplied only through environment variables. It has a 30-second
default timeout, two bounded retries with backoff, sanitized exceptions, and
never logs the key. Tests use `MockProvider` and make no external request.

```powershell
Copy-Item .env.example .env
# Edit .env locally, then export/load its variables without committing it.
$env:RAG_API_BASE='https://provider.example/v1'
$env:RAG_API_KEY='local-secret'
$env:RAG_MODEL='model-name'
python -m src.rag_cli --config configs/rag.yaml --text "Kỹ sư Python backend, REST API và SQL" --question "Các kỹ năng phổ biến là gì?"
streamlit run app_rag.py
```

The code does not automatically parse `.env`, avoiding an additional runtime
dependency; environment injection may be handled by the shell or deployment
platform. `.env` is ignored by Git and `.env.example` contains placeholders only.

## Evaluation

The reviewed, sanitized evaluation v1.0 contains eight contract cases covering
category explanation, skills, experience, retrieved-job QA, hallucinated IDs,
unsupported salary, insufficient evidence, and prompt injection. It is manually
authored and does not use a model under evaluation to create ground truth.

```powershell
python -m scripts.evaluate_rag
python -m pytest -q
```

The current numbers are generated from
`outputs/rag/evaluation/fixture_validator_evaluation.json` into
`reports/phase6_rag_results.md`; do not maintain a second hand-written metric
table here. These values measure the deterministic grounding contract only.

The separate sanitized live-provider set contains 20 cases. Dry-run:
`python -m scripts.evaluate_live_rag`. An explicitly authorized run uses
`python -m scripts.evaluate_live_rag --authorize-live-provider` and may incur
provider cost. Without that authorization, Phase 6 remains CONDITIONAL/BLOCKED.

## Security and limitations

- No raw API key, `.env`, model checkpoint, or generated output is committed.
- Provider errors do not echo credentials or raw transport errors.
- Exact-quote validation proves source traceability, not full semantic entailment;
  a cleverly worded false paraphrase could still cite a related quote.
- Prompt injection is isolated and tested, but no prompt-only defense is perfect.
- Context truncation can omit useful evidence and favor earlier ranked records.
- The evaluation set is small and synthetic/sanitized; live LLM quality, costs,
  rate limits, end-to-end latency, and adversarial robustness need provider-specific review.
- The system has not been deployed or monitored and is not production-ready.
