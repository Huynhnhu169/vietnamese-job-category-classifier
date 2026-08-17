from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from src.retrieval.core import JobRetriever, RetrievalResult, SearchFilters


class PairScorer(Protocol):
    def predict(self, pairs: Sequence[tuple[str, str]], **kwargs) -> object: ...


@dataclass(frozen=True)
class RerankedResult:
    rank: int
    original_rank: int
    document_id: str
    source_job_id: str
    retrieval_score: float
    retrieval_score_type: str
    cross_encoder_score: float | None
    title: str
    category: str
    location: str
    experience: str
    contract_type: str
    salary: str


@dataclass(frozen=True)
class RerankingResponse:
    query: str
    reranking_enabled: bool
    candidate_count: int
    model_name: str | None
    retrieval_latency_ms: float
    reranking_latency_ms: float
    total_latency_ms: float
    results: list[RerankedResult]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["score_note"] = "cross_encoder_score and retrieval_score are different, non-comparable scales" if self.reranking_enabled else "results retain the original retrieval ordering"
        return payload


class CrossEncoderReranker:
    """Score query-document pairs without mixing retrieval and model score scales."""

    _MODELS: dict[tuple[str, str | None, int], PairScorer] = {}

    def __init__(self, corpus: pd.DataFrame, model_name: str, revision: str | None = None, batch_size: int = 16, max_length: int = 256, cache_size: int = 512, scorer: PairScorer | None = None):
        self.corpus = corpus.reset_index(drop=True)
        self.model_name, self.revision = model_name, revision
        self.batch_size, self.max_length = int(batch_size), int(max_length)
        self.cache_size = max(0, int(cache_size))
        self._scorer = scorer
        self._text_by_id = dict(zip(self.corpus["document_id"], self.corpus["canonical_text"].fillna("")))
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()

    def _model(self) -> PairScorer:
        if self._scorer is not None:
            return self._scorer
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from sentence_transformers import CrossEncoder
        key = (self.model_name, self.revision, self.max_length)
        if key not in self._MODELS:
            self._MODELS[key] = CrossEncoder(self.model_name, revision=self.revision, max_length=self.max_length, trust_remote_code=False)
        return self._MODELS[key]

    def make_pairs(self, query: str, candidates: Sequence[RetrievalResult]) -> list[tuple[str, str]]:
        return [(query, self._text_by_id[candidate.document_id]) for candidate in candidates]

    def clear_cache(self) -> None:
        self._cache.clear()

    def _score(self, query: str, candidates: Sequence[RetrievalResult]) -> list[float]:
        scores: list[float | None] = [None] * len(candidates)
        missing_indices, missing_pairs = [], []
        for index, candidate in enumerate(candidates):
            key = (query, candidate.document_id)
            if key in self._cache:
                scores[index] = self._cache.pop(key)
                self._cache[key] = float(scores[index])
            else:
                missing_indices.append(index)
                missing_pairs.append((query, self._text_by_id[candidate.document_id]))
        if missing_pairs:
            predicted = np.asarray(self._model().predict(missing_pairs, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False)).reshape(-1)
            if len(predicted) != len(missing_pairs):
                raise ValueError("Cross-encoder returned an unexpected number of scores")
            for index, value in zip(missing_indices, predicted):
                score = float(value); scores[index] = score
                if self.cache_size:
                    key = (query, candidates[index].document_id)
                    self._cache[key] = score
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return [float(score) for score in scores]

    @staticmethod
    def _result(candidate: RetrievalResult, rank: int, score: float | None) -> RerankedResult:
        return RerankedResult(rank, candidate.rank, candidate.document_id, candidate.source_job_id, candidate.score, candidate.score_type, score, candidate.title, candidate.category, candidate.location, candidate.experience, candidate.contract_type, candidate.salary)

    def rerank(self, query: str, candidates: Sequence[RetrievalResult], top_k: int) -> list[RerankedResult]:
        if not candidates or top_k <= 0:
            return []
        scores = self._score(query, candidates)
        ordered = sorted(zip(candidates, scores), key=lambda item: (-item[1], item[0].rank, item[0].document_id))
        return [self._result(candidate, rank, score) for rank, (candidate, score) in enumerate(ordered[:top_k], 1)]


class RerankedJobRetriever:
    def __init__(self, retriever: JobRetriever, reranker: CrossEncoderReranker | None, candidate_k: int = 20, top_k: int = 5, enabled: bool = True):
        self.retriever, self.reranker = retriever, reranker
        self.candidate_k, self.top_k, self.enabled = int(candidate_k), int(top_k), bool(enabled)

    def search(self, query: str, top_k: int | None = None, filters: SearchFilters | None = None, enabled: bool | None = None) -> RerankingResponse:
        limit = self.top_k if top_k is None else int(top_k)
        use_reranking = self.enabled if enabled is None else bool(enabled)
        started = time.perf_counter()
        candidates = self.retriever.search(query, "hybrid", self.candidate_k, filters)
        retrieved = time.perf_counter()
        if use_reranking:
            if self.reranker is None:
                raise RuntimeError("Re-ranking is enabled but no cross-encoder is configured")
            results = self.reranker.rerank(query, candidates, limit)
        else:
            results = [CrossEncoderReranker._result(candidate, rank, None) for rank, candidate in enumerate(candidates[:limit], 1)]
        finished = time.perf_counter()
        return RerankingResponse(query, use_reranking, len(candidates), self.reranker.model_name if use_reranking and self.reranker else None, (retrieved - started) * 1000, (finished - retrieved) * 1000 if use_reranking else 0.0, (finished - started) * 1000, results)
