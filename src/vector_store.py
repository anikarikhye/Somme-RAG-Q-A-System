"""
Vector store with a pluggable embedding backend.

Default backend is TF-IDF (scikit-learn): free, fully offline, no model
downloads, deterministic. It's sparse lexical/topical similarity rather than
a dense neural embedding, but the interface below is exactly what you'd
implement for a real embedding model — swap `TfidfBackend` for
`SentenceTransformerBackend` (or an OpenAI/Voyage API backend) the moment
you have the budget/connectivity for one, with no changes needed anywhere
else in the pipeline.
"""
from __future__ import annotations

import math
import pickle
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk


# ---------------------------------------------------------------------------
# Embedding backend interface
# ---------------------------------------------------------------------------

class EmbeddingBackend(ABC):
    @abstractmethod
    def fit(self, texts: List[str]) -> None: ...

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray: ...


class TfidfBackend(EmbeddingBackend):
    """Free, local, no downloads. Good semantic-ish baseline via shared
    vocabulary / topic terms. English stop-words removed, unigrams+bigrams
    so short historical phrases ("machine gun", "no man's land") stay
    meaningful units."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        self.vectorizer.fit(texts)
        self._fitted = True

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before encode().")
        return self.vectorizer.transform(texts).toarray()


class SentenceTransformerBackend(EmbeddingBackend):
    """Dense neural embeddings via sentence-transformers. Requires the
    `sentence-transformers` package and internet access to Hugging Face on
    first run to download model weights. Not used by default because it
    needs a download; wire it in by passing backend="sentence_transformer"
    to VectorStore once you have connectivity."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # deferred import
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: List[str]) -> None:
        pass  # pretrained model, nothing to fit

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False)


class BM25Backend(EmbeddingBackend):
    """Pure-Python Okapi BM25 backend (no extra dependencies).

    `search()` returns exact Okapi BM25 scores. `encode()` produces BM25-
    weighted term vectors so the existing MMR step can compute relevance and
    redundancy without relying on TF-IDF or neural embeddings.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.index = BM25Index(k1=k1, b=b)
        self.vocab: Dict[str, int] = {}

    def fit(self, texts: List[str]) -> None:
        self.index.fit(texts)
        self.vocab = {term: i for i, term in enumerate(sorted(self.index.idf))}

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self.vocab or self.index.avgdl == 0:
            return np.zeros((len(texts), 1), dtype=np.float32)
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        k1, b, avgdl = self.index.k1, self.index.b, self.index.avgdl
        for row, text in enumerate(texts):
            counts = Counter(_bm25_tokenize(text))
            dl = sum(counts.values())
            if dl == 0:
                continue
            denom_base = k1 * (1.0 - b + b * (dl / avgdl))
            for term, tf in counts.items():
                col = self.vocab.get(term)
                if col is None:
                    continue
                idf = self.index.idf[term]
                mat[row, col] = idf * (tf * (k1 + 1.0)) / (tf + denom_base)
        return mat

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        return self.index.search(query, top_k=top_k)


BACKENDS = {
    "tfidf": TfidfBackend,
    "sentence_transformer": SentenceTransformerBackend,
    "bm25": BM25Backend,
}

VALID_BACKENDS = [*BACKENDS.keys(), "hybrid"]


# ---------------------------------------------------------------------------
# Sparse keyword index (Okapi BM25) for hybrid retrieval
# ---------------------------------------------------------------------------

def _bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """Pure-Python Okapi BM25 index (no extra dependencies)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = []
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}

    def fit(self, texts: List[str]) -> None:
        tokenized = [_bm25_tokenize(t) for t in texts]
        self.doc_freqs = [Counter(tokens) for tokens in tokenized]
        self.doc_lens = [len(tokens) for tokens in tokenized]
        n_docs = len(tokenized)
        self.avgdl = (sum(self.doc_lens) / n_docs) if n_docs else 0.0

        df: Counter = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        if not self.doc_freqs or self.avgdl == 0:
            return []
        q_terms = _bm25_tokenize(query)
        if not q_terms:
            return []

        scores: List[Tuple[int, float]] = []
        for idx, counts in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[int, float]]],
    rrf_k: int = 60,
) -> List[Tuple[int, float]]:
    """Combine ranked (doc_idx, score) lists using reciprocal rank fusion."""
    fused: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _) in enumerate(ranked, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, backend: str = "tfidf", rrf_k: int = 60):
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend '{backend}'. Options: {VALID_BACKENDS}")
        self.backend_name = backend
        self.rrf_k = rrf_k
        if backend == "hybrid":
            self.backend: EmbeddingBackend = SentenceTransformerBackend()
            self.bm25: BM25Index | None = BM25Index()
        else:
            self.backend = BACKENDS[backend]()
            self.bm25 = None
        self.chunks: List[Chunk] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.backend.fit(texts)
        if self.backend_name == "bm25":
            self.matrix = np.empty((len(texts), 0), dtype=np.float32)
        else:
            self.matrix = self.backend.encode(texts)
        if self.bm25 is not None:
            self.bm25.fit(texts)

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_vec = self.backend.encode([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top_idx if sims[i] > 0]

    def search(self, query: str, top_k: int = 5) -> List[ScoredChunk]:
        if self.matrix is None or not self.chunks:
            return []
        if self.backend_name == "bm25" and isinstance(self.backend, BM25Backend):
            hits = self.backend.search(query, top_k=top_k)
            return [ScoredChunk(chunk=self.chunks[i], score=score) for i, score in hits]
        if self.backend_name == "hybrid" and self.bm25 is not None:
            pool_k = min(len(self.chunks), max(top_k, 60))
            dense_hits = self._dense_search(query, top_k=pool_k)
            bm25_hits = self.bm25.search(query, top_k=pool_k)
            fused = reciprocal_rank_fusion([bm25_hits, dense_hits], rrf_k=self.rrf_k)
            return [
                ScoredChunk(chunk=self.chunks[i], score=float(score))
                for i, score in fused[:top_k]
            ]
        hits = self._dense_search(query, top_k=top_k)
        return [ScoredChunk(chunk=self.chunks[i], score=score) for i, score in hits]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "VectorStore":
        with open(path, "rb") as f:
            return pickle.load(f)
