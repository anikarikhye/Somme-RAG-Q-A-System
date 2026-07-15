"""
Citation-backed answer generation.

Every backend receives the same thing: a query + a list of ScoredChunk
(retrieved, source-tagged text). Every backend must return an Answer whose
`references` list traces back to the exact chunks used, so the system never
produces an ungrounded claim.

Backends:
  - ExtractiveBackend: FREE, fully local, no API/model download. Composes
    an answer directly from retrieved sentences. Default.
  - OllamaBackend: FREE, local LLM via https://ollama.com (you run the
    server; e.g. `ollama run llama3.2`). Fluent prose, still citation-tagged.
  - AnthropicBackend: paid API (api.anthropic.com), for highest-quality
    fluent generation if you have a key.
"""
from __future__ import annotations

import json
import re
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from .vector_store import ScoredChunk


@dataclass
class Reference:
    tag: str            # e.g. "[1]"
    source_id: str
    title: str
    author: str
    date: str
    doc_type: str
    source_url: str
    snippet: str


@dataclass
class Answer:
    text: str
    references: List[Reference]

    def format(self) -> str:
        out = [self.text.strip(), "", "References:"]
        for r in self.references:
            out.append(
                f"  {r.tag} {r.title} — {r.author} ({r.date}, {r.doc_type}) "
                f"[{r.source_id}] {r.source_url}"
            )
        return "\n".join(out)


def _build_references(scored_chunks: List[ScoredChunk]) -> List[Reference]:
    refs = []
    for i, sc in enumerate(scored_chunks, start=1):
        c = sc.chunk
        snippet = c.text if len(c.text) <= 220 else c.text[:217] + "..."
        refs.append(Reference(
            tag=f"[{i}]", source_id=c.source_id, title=c.title, author=c.author,
            date=c.date, doc_type=c.doc_type, source_url=c.source_url, snippet=snippet,
        ))
    return refs


class GenerationBackend(ABC):
    @abstractmethod
    def generate(self, query: str, scored_chunks: List[ScoredChunk]) -> Answer: ...


# ---------------------------------------------------------------------------
# Free, local, no-API default
# ---------------------------------------------------------------------------

class ExtractiveBackend(GenerationBackend):
    """No LLM call. Selects the most query-relevant sentences from the
    retrieved chunks and assembles them into a cited answer. Zero cost,
    zero setup, always available as a fallback."""

    def generate(self, query: str, scored_chunks: List[ScoredChunk]) -> Answer:
        if not scored_chunks:
            return Answer(
                text="No relevant passages were found in the corpus for this question.",
                references=[],
            )

        refs = _build_references(scored_chunks)
        query_terms = set(re.findall(r"\w+", query.lower()))

        lines = [f"Based on {len(scored_chunks)} retrieved source passage(s):"]
        for ref, sc in zip(refs, scored_chunks):
            sentence = _best_sentence(sc.chunk.text, query_terms)
            lines.append(f"- {sentence} {ref.tag}")

        return Answer(text="\n".join(lines), references=refs)


def _best_sentence(text: str, query_terms: set) -> str:
    from .chunking import split_sentences
    sentences = split_sentences(text) or [text]
    best, best_score = sentences[0], -1
    for s in sentences:
        terms = set(re.findall(r"\w+", s.lower()))
        overlap = len(terms & query_terms)
        if overlap > best_score:
            best, best_score = s, overlap
    return best


# ---------------------------------------------------------------------------
# Free, local LLM via Ollama
# ---------------------------------------------------------------------------

class OllamaBackend(GenerationBackend):
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    def generate(self, query: str, scored_chunks: List[ScoredChunk]) -> Answer:
        if not scored_chunks:
            return Answer(text="No relevant passages were found in the corpus.", references=[])

        refs = _build_references(scored_chunks)
        context = "\n\n".join(f"{r.tag} ({r.title}, {r.date}): {sc.chunk.text}"
                               for r, sc in zip(refs, scored_chunks))
        prompt = (
            "You are a historical research assistant answering questions about the "
            "Battle of the Somme using ONLY the numbered source excerpts below. "
            "Cite the relevant [n] tag after every claim. If the excerpts don't "
            "answer the question, say so.\n\n"
            f"SOURCES:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
        )

        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read())

        return Answer(text=result.get("response", "").strip(), references=refs)


# ---------------------------------------------------------------------------
# Paid: Anthropic API
# ---------------------------------------------------------------------------

class AnthropicBackend(GenerationBackend):
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self.model = model
        import os
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to use the Anthropic backend.")

    def generate(self, query: str, scored_chunks: List[ScoredChunk]) -> Answer:
        if not scored_chunks:
            return Answer(text="No relevant passages were found in the corpus.", references=[])

        refs = _build_references(scored_chunks)
        context = "\n\n".join(f"{r.tag} ({r.title}, {r.date}): {sc.chunk.text}"
                               for r, sc in zip(refs, scored_chunks))
        prompt = (
            "You are a historical research assistant answering questions about the "
            "Battle of the Somme using ONLY the numbered source excerpts below. "
            "Cite the relevant [n] tag after every claim. If the excerpts don't "
            "answer the question, say so.\n\n"
            f"SOURCES:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
        )

        body = json.dumps({
            "model": self.model,
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read())

        text = "".join(block.get("text", "") for block in result.get("content", []))
        return Answer(text=text.strip(), references=refs)


BACKENDS = {
    "extractive": ExtractiveBackend,
    "ollama": OllamaBackend,
    "anthropic": AnthropicBackend,
}
