"""
Document loading + custom chunking pipeline.

Each source .txt file has a metadata header (TITLE/AUTHOR/DATE/DOC_TYPE/
SOURCE_URL) separated from the body by a line of "---". We parse the
header into structured metadata, then chunk the body text into overlapping,
sentence-aware windows so no chunk splits mid-sentence and every chunk still
carries enough surrounding context to be independently readable and
citable.
"""
from __future__ import annotations

import re
import glob
import os
from dataclasses import dataclass, field
from typing import List, Dict


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Document:
    source_id: str          # filename stem, stable unique id
    title: str
    author: str
    date: str
    doc_type: str
    source_url: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    title: str
    author: str
    date: str
    doc_type: str
    source_url: str
    text: str
    chunk_index: int        # position within the source document
    char_start: int
    char_end: int


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_HEADER_KEYS = ["TITLE", "AUTHOR", "DATE", "DOC_TYPE", "SOURCE_URL"]


def load_document(path: str) -> Document:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    if "---" not in raw:
        raise ValueError(f"{path}: missing '---' header/body separator")

    header_block, body = raw.split("---", 1)
    meta: Dict[str, str] = {}
    for line in header_block.strip().splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().upper()
        if key in _HEADER_KEYS:
            meta[key] = val.strip()

    missing = [k for k in _HEADER_KEYS if k not in meta]
    if missing:
        raise ValueError(f"{path}: missing header fields {missing}")

    # Strip the NOTE TO USER placeholder disclaimer from indexed text, if present,
    # so it never pollutes retrieval or gets cited as though it were content.
    body = re.sub(r"^NOTE TO USER:.*?(?=\n\n)", "", body.strip(), flags=re.S).strip()

    source_id = os.path.splitext(os.path.basename(path))[0]
    return Document(
        source_id=source_id,
        title=meta["TITLE"],
        author=meta["AUTHOR"],
        date=meta["DATE"],
        doc_type=meta["DOC_TYPE"],
        source_url=meta["SOURCE_URL"],
        text=body,
    )


def load_corpus(data_dir: str) -> List[Document]:
    paths = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    docs = []
    for p in paths:
        if os.path.basename(p).startswith("_"):  # skip _TEMPLATE.txt etc
            continue
        docs.append(load_document(p))
    return docs


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter (no external NLP dependency)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = _SENTENCE_SPLIT.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_document(
    doc: Document,
    target_chunk_chars: int = 800,
    overlap_sentences: int = 2,
) -> List[Chunk]:
    """
    Sentence-aware sliding-window chunking:
    - Accumulate whole sentences until adding another would exceed
      target_chunk_chars.
    - Start the next chunk `overlap_sentences` sentences back, so context
      isn't lost at chunk boundaries.
    - Track char_start/char_end in the original document text for
      traceability (used later to show exact provenance).
    """
    sentences = split_sentences(doc.text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    i = 0
    chunk_index = 0
    cursor = 0  # search position in doc.text for char offsets

    while i < len(sentences):
        current: List[str] = []
        length = 0
        j = i
        while j < len(sentences) and (length + len(sentences[j]) <= target_chunk_chars or not current):
            current.append(sentences[j])
            length += len(sentences[j]) + 1
            j += 1

        chunk_text = " ".join(current)

        char_start = doc.text.find(current[0], cursor)
        if char_start == -1:
            char_start = doc.text.find(current[0])
        char_end = char_start + len(chunk_text) if char_start != -1 else -1
        cursor = max(char_start, 0)

        chunks.append(
            Chunk(
                chunk_id=f"{doc.source_id}::chunk{chunk_index}",
                source_id=doc.source_id,
                title=doc.title,
                author=doc.author,
                date=doc.date,
                doc_type=doc.doc_type,
                source_url=doc.source_url,
                text=chunk_text,
                chunk_index=chunk_index,
                char_start=char_start,
                char_end=char_end,
            )
        )
        chunk_index += 1

        if j >= len(sentences):
            break
        i = max(j - overlap_sentences, i + 1)  # always make forward progress

    return chunks


def chunk_corpus(docs: List[Document], **kwargs) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, **kwargs))
    return all_chunks
