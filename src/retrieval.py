"""
Retrieval layer: wraps VectorStore.search with optional Maximal Marginal
Relevance (MMR) re-ranking so results aren't all near-duplicate chunks from
the same single document when several sources are relevant.
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .vector_store import VectorStore, ScoredChunk


def retrieve(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    fetch_k: int = 20,
    use_mmr: bool = True,
    diversity: float = 0.4,
) -> List[ScoredChunk]:
    """
    fetch_k candidates are pulled first, then MMR selects top_k that balance
    relevance to the query against redundancy with already-selected chunks.
    `diversity` in [0, 1]: 0 = pure relevance ranking, 1 = maximize novelty.
    """
    candidates = store.search(query, top_k=fetch_k)
    if not candidates:
        return []
    if not use_mmr or len(candidates) <= top_k:
        return candidates[:top_k]

    texts = [c.chunk.text for c in candidates]
    cand_vecs = store.backend.encode(texts)
    q_vec = store.backend.encode([query])
    relevance = cosine_similarity(q_vec, cand_vecs)[0]

    selected: List[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected) < top_k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            selected_vecs = cand_vecs[selected]
            def mmr_score(i):
                redundancy = cosine_similarity([cand_vecs[i]], selected_vecs)[0].max()
                return (1 - diversity) * relevance[i] - diversity * redundancy
            best = max(remaining, key=mmr_score)
        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]
