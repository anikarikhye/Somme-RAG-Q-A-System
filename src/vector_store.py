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

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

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


BACKENDS = {
    "tfidf": TfidfBackend,
    "sentence_transformer": SentenceTransformerBackend,
}


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, backend: str = "tfidf"):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend '{backend}'. Options: {list(BACKENDS)}")
        self.backend_name = backend
        self.backend: EmbeddingBackend = BACKENDS[backend]()
        self.chunks: List[Chunk] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.backend.fit(texts)
        self.matrix = self.backend.encode(texts)

    def search(self, query: str, top_k: int = 5) -> List[ScoredChunk]:
        if self.matrix is None or not self.chunks:
            return []
        q_vec = self.backend.encode([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(sims[i])) for i in top_idx if sims[i] > 0]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "VectorStore":
        with open(path, "rb") as f:
            return pickle.load(f)
