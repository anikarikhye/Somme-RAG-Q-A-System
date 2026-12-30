#!/usr/bin/env python3
"""Evaluate retrieval against labelled questions in questions.txt."""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.chunking import load_document
from src.retrieval import retrieve
from src.vector_store import VectorStore

_FIELD_RE = re.compile(r"^(Q|A|FILE|PROOF)\s*:\s*(.*)$", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Collapse all whitespace (spaces, line breaks) and ignore case."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_source_id(name: str) -> str:
    """Strip optional directory path and trailing .txt, ignoring case."""
    base = os.path.basename(name.strip())
    if base.lower().endswith(".txt"):
        base = base[:-4]
    return base.casefold()


def parse_questions(path: str) -> List[Dict[str, str]]:
    """Parse blocks of Q, A, FILE, PROOF from a plain-text file.

    Handles blocks with or without blank lines between them, and allows
    multi-line field values.
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    questions: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    last_key: str | None = None

    def flush() -> None:
        if current:
            questions.append(current.copy())
            current.clear()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            last_key = None
            continue

        match = _FIELD_RE.match(line)
        if match:
            key = match.group(1).upper()
            val = match.group(2).strip()
            if key == "Q" and current:
                flush()
            current[key] = val
            last_key = key
        elif last_key is not None:
            current[last_key] = f"{current[last_key]} {line}".strip()

    flush()
    return questions


def find_source_file(data_dir: str, target_id: str) -> str | None:
    """Locate the .txt file in data_dir matching target_id (case-insensitive)."""
    if not os.path.isdir(data_dir):
        return None
    for entry in sorted(os.listdir(data_dir)):
        if entry.lower().endswith(".txt") and not entry.startswith("_"):
            if normalize_source_id(entry) == target_id:
                return os.path.join(data_dir, entry)
    return None


def check_proofs(
    questions: List[Dict[str, str]],
    store: VectorStore,
    data_dir: str,
) -> int:
    """Warn if any PROOF is missing from its source file or split across chunks."""
    chunks_by_source: Dict[str, List[str]] = {}
    for c in store.chunks:
        sid = normalize_source_id(c.source_id)
        chunks_by_source.setdefault(sid, []).append(normalize_text(c.text))

    doc_text_cache: Dict[str, str] = {}
    warnings = 0

    for idx, item in enumerate(questions, start=1):
        file_raw = item.get("FILE", "").strip()
        if file_raw.lower() == "none":
            continue

        q_text = item.get("Q", "").strip()
        proof_raw = item.get("PROOF", "").strip()
        target_id = normalize_source_id(file_raw)
        proof_norm = normalize_text(proof_raw)

        if not proof_norm:
            print(f"WARNING [Q{idx}]: Empty PROOF for {file_raw!r} ({q_text})")
            warnings += 1
            continue

        # 1. Check whether PROOF exists in the source file on disk.
        if target_id not in doc_text_cache:
            src_path = find_source_file(data_dir, target_id)
            if src_path is None:
                doc_text_cache[target_id] = ""
                print(
                    f"WARNING [Q{idx}]: Source file not found in {data_dir} "
                    f"for FILE={file_raw!r} ({q_text})"
                )
                warnings += 1
                continue
            doc = load_document(src_path)
            doc_text_cache[target_id] = normalize_text(doc.text)

        doc_norm = doc_text_cache[target_id]
        if not doc_norm:
            print(
                f"WARNING [Q{idx}]: Source file missing or empty "
                f"for FILE={file_raw!r} ({q_text})"
            )
            warnings += 1
            continue

        if proof_norm not in doc_norm:
            print(
                f"WARNING [Q{idx}]: PROOF not found in {file_raw}: "
                f"{proof_raw!r} ({q_text})"
            )
            warnings += 1
            continue

        # 2. Check whether PROOF fits intact inside at least one indexed chunk.
        file_chunks = chunks_by_source.get(target_id, [])
        if not file_chunks:
            print(
                f"WARNING [Q{idx}]: File {file_raw!r} has no chunks in the index "
                f"(re-run ingest.py?) ({q_text})"
            )
            warnings += 1
        elif not any(proof_norm in chunk_norm for chunk_norm in file_chunks):
            print(
                f"WARNING [Q{idx}]: PROOF is split across chunks in {file_raw}: "
                f"{proof_raw!r} ({q_text})"
            )
            warnings += 1

    return warnings


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate retrieval hit@5 and MRR.")
    ap.add_argument("--questions", default="questions.txt")
    ap.add_argument("--index-path", default="index/store.pkl")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-mmr", action="store_true", help="Disable MMR re-ranking")
    args = ap.parse_args()

    questions = parse_questions(args.questions)
    store = VectorStore.load(args.index_path)

    warnings = check_proofs(questions, store, args.data_dir)
    if warnings:
        print(f"({warnings} warning(s) above)\n")

    hits = 0
    rr_sum = 0.0
    scored = 0
    skipped = 0

    for idx, item in enumerate(questions, start=1):
        file_raw = item.get("FILE", "").strip()
        q_text = item.get("Q", "").strip()
        proof_raw = item.get("PROOF", "").strip()

        if file_raw.lower() == "none":
            skipped += 1
            print(f"[Q{idx}] SKIP (FILE: none): {q_text}")
            continue

        target_id = normalize_source_id(file_raw)
        proof_norm = normalize_text(proof_raw)
        top_chunks = retrieve(store, q_text, top_k=args.top_k, use_mmr=not args.no_mmr)

        hit_rank = None
        for rank, sc in enumerate(top_chunks, start=1):
            chunk_id = normalize_source_id(sc.chunk.source_id)
            if chunk_id == target_id and proof_norm and proof_norm in normalize_text(sc.chunk.text):
                hit_rank = rank
                break

        scored += 1
        if hit_rank is not None:
            hits += 1
            rr_sum += 1.0 / hit_rank
            print(f"[Q{idx}] HIT  (rank {hit_rank}): {q_text}")
        else:
            print(f"[Q{idx}] MISS: {q_text}")

    print()
    if scored == 0:
        print("No answerable questions scored.")
        return

    hit_rate = hits / scored
    mrr = rr_sum / scored
    print(f"Scored {scored} question(s) (skipped {skipped})")
    print(f"Hit rate@{args.top_k}: {hits}/{scored} ({hit_rate:.3f}, {hit_rate * 100:.1f}%)")
    print(f"MRR@{args.top_k}:      {mrr:.3f}")


if __name__ == "__main__":
    main()
