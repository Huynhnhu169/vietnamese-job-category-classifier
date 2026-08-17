from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_quality import normalize_unicode
from src.load_data import load_jobs
from src.transformer_data import attach_fixed_splits, load_fixed_split_manifest, sha256_file
from src.utils import project_path, write_json

TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ_+#.]+", re.UNICODE)
CORPUS_COLUMNS = [
    "document_id", "source_job_id", "text_hash", "split", "title", "canonical_text", "category", "location",
    "experience", "contract_type", "salary", "salary_min", "salary_max", "salary_avg",
]


def tokenize_vietnamese(value: object) -> list[str]:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    return TOKEN_RE.findall(text)


def stable_document_id(text_hash: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{64}", str(text_hash)):
        raise ValueError("text_hash must be a lowercase SHA-256 value")
    return f"vietjobs:{text_hash[:24]}"


def corpus_fingerprint(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in frame.sort_values("document_id")[CORPUS_COLUMNS].fillna("").itertuples(index=False, name=None):
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_corpus(config: dict) -> tuple[pd.DataFrame, dict]:
    jobs, using_sample, source = load_jobs(config, transformer_text=True)
    if using_sample:
        raise ValueError("Official retrieval corpus requires the verified full dataset")
    split_cfg = config["split"]
    manifest = load_fixed_split_manifest(split_cfg["manifest_path"], split_cfg["manifest_sha256"])
    assigned = attach_fixed_splits(jobs, manifest)
    retrieval_cfg = config["retrieval"]
    allowed = set(retrieval_cfg["corpus_splits"])
    forbidden = set(retrieval_cfg.get("forbidden_splits", []))
    if allowed & forbidden:
        raise ValueError("Corpus and forbidden split sets overlap")
    corpus = select_corpus_splits(assigned, allowed, forbidden)
    corpus["document_id"] = corpus["text_hash"].map(stable_document_id)
    corpus["source_job_id"] = corpus["job_id"].astype(str)
    for column in CORPUS_COLUMNS:
        if column not in corpus:
            corpus[column] = ""
    corpus = corpus[CORPUS_COLUMNS].sort_values("document_id").reset_index(drop=True)
    if corpus["document_id"].duplicated().any() or corpus["text_hash"].duplicated().any():
        raise AssertionError("Retrieval corpus IDs and hashes must be unique")
    metadata = {
        "corpus_fingerprint": corpus_fingerprint(corpus),
        "source_dataset": str(source),
        "source_dataset_sha256": sha256_file(source),
        "split_manifest_sha256": sha256_file(split_cfg["manifest_path"]),
        "corpus_splits": sorted(allowed),
        "forbidden_splits": sorted(forbidden),
        "row_count": len(corpus),
        "category_count": int(corpus["category"].nunique()),
        "id_policy": "vietjobs:first_24_hex_of_canonical_text_sha256",
        "duplicate_policy": "Phase 1 remove conflicting hashes and retain one exact text-label record",
    }
    return corpus, metadata


def select_corpus_splits(frame: pd.DataFrame, allowed: set[str], forbidden: set[str]) -> pd.DataFrame:
    if allowed & forbidden:
        raise ValueError("Corpus and forbidden split sets overlap")
    corpus = frame[frame["split"].isin(allowed)].copy()
    if set(corpus["split"]) & forbidden:
        raise AssertionError("Forbidden split leakage in retrieval corpus")
    return corpus


def save_corpus(corpus: pd.DataFrame, metadata: dict, config: dict) -> None:
    cfg = config["retrieval"]
    path = project_path(cfg["corpus_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(path, index=False, encoding="utf-8-sig")
    write_json(cfg["corpus_metadata_path"], metadata)


def load_corpus(config: dict) -> tuple[pd.DataFrame, dict]:
    cfg = config["retrieval"]
    corpus = pd.read_csv(project_path(cfg["corpus_path"]), encoding="utf-8-sig", dtype=str).fillna("")
    metadata = json.loads(project_path(cfg["corpus_metadata_path"]).read_text(encoding="utf-8"))
    if corpus_fingerprint(corpus) != metadata["corpus_fingerprint"]:
        raise ValueError("Retrieval corpus fingerprint mismatch")
    return corpus, metadata


@dataclass(frozen=True)
class SearchFilters:
    category: str | None = None
    location: str | None = None
    experience: str | None = None
    contract_type: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    rank: int
    document_id: str
    source_job_id: str
    score: float
    score_type: str
    title: str
    category: str
    location: str
    experience: str
    contract_type: str
    salary: str


def filter_mask(corpus: pd.DataFrame, filters: SearchFilters | None) -> np.ndarray:
    mask = np.ones(len(corpus), dtype=bool)
    if not filters:
        return mask
    for field in ("category", "location", "experience", "contract_type"):
        expected = normalize_unicode(getattr(filters, field) or "").casefold()
        if expected:
            values = corpus[field].fillna("").map(lambda value: normalize_unicode(value).casefold())
            mask &= values.str.contains(re.escape(expected), regex=True).to_numpy()
    return mask


class BM25Index:
    def __init__(self, corpus: pd.DataFrame, k1: float = 1.5, b: float = 0.75):
        from scipy.sparse import csr_matrix
        self.corpus = corpus.reset_index(drop=True)
        self.k1, self.b = float(k1), float(b)
        tokenized = [tokenize_vietnamese(text) for text in self.corpus["canonical_text"]]
        vocabulary = sorted({token for document in tokenized for token in document})
        self.vocabulary = {token: index for index, token in enumerate(vocabulary)}
        rows, columns, values = [], [], []
        for row, tokens in enumerate(tokenized):
            for token, frequency in Counter(tokens).items():
                rows.append(row); columns.append(self.vocabulary[token]); values.append(frequency)
        self.term_frequencies = csr_matrix((np.asarray(values, dtype=np.float32), (rows, columns)), shape=(len(tokenized), len(vocabulary)))
        self._csc = self.term_frequencies.tocsc()
        self.doc_lengths = np.asarray([len(tokens) for tokens in tokenized], dtype=np.float32)
        self.avgdl = float(self.doc_lengths.mean()) if len(self.doc_lengths) else 0.0

    def search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[tuple[int, float]]:
        tokens = tokenize_vietnamese(query)
        if not tokens:
            return []
        scores = np.zeros(len(self.corpus), dtype=np.float64)
        n_docs = len(self.corpus)
        for token, query_frequency in Counter(tokens).items():
            column = self.vocabulary.get(token)
            if column is None:
                continue
            start, end = self._csc.indptr[column], self._csc.indptr[column + 1]
            document_indices = self._csc.indices[start:end]
            frequencies = self._csc.data[start:end]
            idf = math.log(1.0 + (n_docs - len(document_indices) + 0.5) / (len(document_indices) + 0.5))
            denominator = frequencies + self.k1 * (1 - self.b + self.b * self.doc_lengths[document_indices] / self.avgdl)
            scores[document_indices] += query_frequency * idf * frequencies * (self.k1 + 1) / denominator
        scores[~filter_mask(self.corpus, filters)] = -np.inf
        indices = np.flatnonzero(np.isfinite(scores) & (scores > 0))
        ordered = indices[np.argsort(-scores[indices], kind="stable")][:top_k]
        return [(int(index), float(scores[index])) for index in ordered]

    def save(self, path: str | Path, corpus_fingerprint_value: str) -> None:
        from scipy.sparse import save_npz
        target = project_path(path); target.parent.mkdir(parents=True, exist_ok=True)
        save_npz(target, self.term_frequencies, compressed=True)
        state = {"version": 1, "corpus_fingerprint": corpus_fingerprint_value, "k1": self.k1, "b": self.b, "avgdl": self.avgdl, "vocabulary": self.vocabulary}
        write_json(str(target) + ".metadata.json", state)

    @classmethod
    def load(cls, path: str | Path, corpus: pd.DataFrame, expected_fingerprint: str) -> "BM25Index":
        from scipy.sparse import load_npz
        target = project_path(path)
        state = json.loads(Path(str(target) + ".metadata.json").read_text(encoding="utf-8"))
        if state["corpus_fingerprint"] != expected_fingerprint:
            raise ValueError("BM25/corpus fingerprint mismatch")
        obj = cls.__new__(cls)
        obj.corpus, obj.k1, obj.b = corpus.reset_index(drop=True), state["k1"], state["b"]
        obj.vocabulary, obj.avgdl = {token: int(index) for token, index in state["vocabulary"].items()}, state["avgdl"]
        obj.term_frequencies = load_npz(target).tocsr(); obj._csc = obj.term_frequencies.tocsc()
        obj.doc_lengths = np.asarray(obj.term_frequencies.sum(axis=1)).ravel().astype(np.float32)
        return obj


class DenseIndex:
    _ENCODERS: dict[str, object] = {}

    def __init__(self, corpus: pd.DataFrame, embeddings: np.ndarray, index, model_name: str, max_length: int = 128):
        self.corpus, self.embeddings, self.index, self.model_name = corpus.reset_index(drop=True), embeddings, index, model_name
        self.max_length = int(max_length)

    @staticmethod
    def _encoder(model_name: str):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError("Install pinned sentence-transformers and faiss-cpu dependencies") from error
        if model_name not in DenseIndex._ENCODERS:
            DenseIndex._ENCODERS[model_name] = SentenceTransformer(model_name)
        return DenseIndex._ENCODERS[model_name]

    @classmethod
    def build(cls, corpus: pd.DataFrame, model_name: str, batch_size: int = 64, max_length: int = 512):
        import faiss
        encoder = cls._encoder(model_name)
        encoder.max_seq_length = int(max_length)
        texts = [f"passage: {text}" for text in corpus["canonical_text"]]
        embeddings = encoder.encode(texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True).astype("float32")
        index = faiss.IndexFlatIP(embeddings.shape[1]); index.add(embeddings)
        return cls(corpus, embeddings, index, model_name, max_length)

    def search(self, query: str, top_k: int, filters: SearchFilters | None = None) -> list[tuple[int, float]]:
        if not tokenize_vietnamese(query):
            return []
        encoder = self._encoder(self.model_name)
        encoder.max_seq_length = self.max_length
        vector = encoder.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True).astype("float32")[0]
        mask = filter_mask(self.corpus, filters)
        if filters and not mask.all():
            candidates = np.flatnonzero(mask)
            scores = self.embeddings[candidates] @ vector
            order = np.argsort(-scores, kind="stable")[:top_k]
            return [(int(candidates[i]), float(scores[i])) for i in order]
        scores, indices = self.index.search(vector[None, :], min(top_k, len(self.corpus)))
        return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

    def save(self, config: dict, corpus_fingerprint_value: str) -> None:
        import faiss
        cfg = config["retrieval"]
        index_path = project_path(cfg["dense_index_path"]); index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        np.save(project_path(cfg["dense_embeddings_path"]), self.embeddings)
        write_json(cfg["vector_mapping_path"], [str(value) for value in self.corpus["document_id"]])
        write_json(cfg["dense_metadata_path"], {"model_name": self.model_name, "max_length": self.max_length, "corpus_fingerprint": corpus_fingerprint_value, "dimension": int(self.embeddings.shape[1]), "normalized": True, "similarity": "cosine_via_inner_product", "faiss_index": "IndexFlatIP"})

    @classmethod
    def load(cls, corpus: pd.DataFrame, config: dict, expected_fingerprint: str):
        import faiss
        cfg = config["retrieval"]
        metadata = json.loads(project_path(cfg["dense_metadata_path"]).read_text(encoding="utf-8"))
        mapping = json.loads(project_path(cfg["vector_mapping_path"]).read_text(encoding="utf-8"))
        if metadata["corpus_fingerprint"] != expected_fingerprint or mapping != corpus["document_id"].tolist():
            raise ValueError("Dense index/corpus mapping or fingerprint mismatch")
        embeddings = np.load(project_path(cfg["dense_embeddings_path"]), mmap_mode="r")
        return cls(corpus, embeddings, faiss.read_index(str(project_path(cfg["dense_index_path"]))), metadata["model_name"], metadata.get("max_length", 128))


class JobRetriever:
    def __init__(self, corpus: pd.DataFrame, bm25: BM25Index | None = None, dense: DenseIndex | None = None, rrf_k: int = 60, candidate_k: int = 100):
        self.corpus, self.bm25, self.dense = corpus.reset_index(drop=True), bm25, dense
        self.rrf_k, self.candidate_k = int(rrf_k), int(candidate_k)

    def _format(self, ranked: Iterable[tuple[int, float]], score_type: str) -> list[RetrievalResult]:
        results = []
        for rank, (index, score) in enumerate(ranked, 1):
            row = self.corpus.iloc[index]
            results.append(RetrievalResult(rank, row.document_id, row.source_job_id, float(score), score_type, row.title, row.category, row.location, row.experience, row.contract_type, row.salary))
        return results

    def search(self, query: str, method: str = "hybrid", top_k: int = 10, filters: SearchFilters | None = None) -> list[RetrievalResult]:
        if not normalize_unicode(query):
            return []
        if method == "bm25":
            if not self.bm25: raise RuntimeError("BM25 index is not loaded")
            return self._format(self.bm25.search(query, top_k, filters), "bm25")
        if method == "dense":
            if not self.dense: raise RuntimeError("Dense index is not loaded")
            return self._format(self.dense.search(query, top_k, filters), "cosine")
        if method != "hybrid": raise ValueError("method must be bm25, dense, or hybrid")
        if not self.bm25 or not self.dense: raise RuntimeError("Hybrid retrieval requires BM25 and dense indexes")
        sparse = self.bm25.search(query, self.candidate_k, filters)
        dense = self.dense.search(query, self.candidate_k, filters)
        fused: dict[int, float] = defaultdict(float)
        for ranking in (sparse, dense):
            for rank, (index, _) in enumerate(ranking, 1): fused[index] += 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda item: (-item[1], self.corpus.iloc[item[0]].document_id))[:top_k]
        return self._format(ordered, "rrf")

    def search_dicts(self, *args, **kwargs) -> list[dict]:
        return [asdict(result) for result in self.search(*args, **kwargs)]
