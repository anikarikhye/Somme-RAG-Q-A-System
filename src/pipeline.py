from __future__ import annotations

from typing import List

from .chunking import load_corpus, chunk_corpus, Document, Chunk
from .vector_store import VectorStore
from .retrieval import retrieve
from .generation import Answer, BACKENDS as GEN_BACKENDS


class SommeRAG:
    def __init__(self, embedding_backend: str = "tfidf", generation_backend: str = "extractive", **gen_kwargs):
        self.store = VectorStore(backend=embedding_backend)
        if generation_backend not in GEN_BACKENDS:
            raise ValueError(f"Unknown generation backend '{generation_backend}'. Options: {list(GEN_BACKENDS)}")
        self.generator = GEN_BACKENDS[generation_backend](**gen_kwargs)
        self.docs: List[Document] = []
        self.chunks: List[Chunk] = []

    def ingest(self, data_dir: str, **chunk_kwargs) -> None:
        self.docs = load_corpus(data_dir)
        if not self.docs:
            raise RuntimeError(f"No source .txt files found in {data_dir}")
        self.chunks = chunk_corpus(self.docs, **chunk_kwargs)
        self.store.build(self.chunks)

    def save_index(self, path: str) -> None:
        self.store.save(path)

    def load_index(self, path: str) -> None:
        self.store = VectorStore.load(path)

    def ask(self, question: str, top_k: int = 5) -> Answer:
        scored = retrieve(self.store, question, top_k=top_k)
        return self.generator.generate(question, scored)

    def stats(self) -> dict:
        sources_by_type: dict = {}
        for d in self.docs:
            sources_by_type[d.doc_type] = sources_by_type.get(d.doc_type, 0) + 1
        return {
            "num_documents": len(self.docs),
            "num_chunks": len(self.chunks),
            "sources_by_type": sources_by_type,
        }
