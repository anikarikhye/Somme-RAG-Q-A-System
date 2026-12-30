#!/usr/bin/env python3
"""Build (or rebuild) the vector index from data/raw/*.txt."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import SommeRAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--index-path", default="index/store.pkl")
    ap.add_argument("--embedding-backend", default="tfidf", choices=["tfidf", "sentence_transformer", "bm25", "hybrid"])
    ap.add_argument("--chunk-chars", type=int, default=800)
    ap.add_argument("--overlap-sentences", type=int, default=2)
    args = ap.parse_args()

    rag = SommeRAG(embedding_backend=args.embedding_backend)
    rag.ingest(args.data_dir, target_chunk_chars=args.chunk_chars, overlap_sentences=args.overlap_sentences)

    os.makedirs(os.path.dirname(args.index_path), exist_ok=True)
    rag.save_index(args.index_path)

    stats = rag.stats()
    print(f"Indexed {stats['num_documents']} documents -> {stats['num_chunks']} chunks")
    print(f"Sources by type: {stats['sources_by_type']}")
    print(f"Index saved to {args.index_path}")


if __name__ == "__main__":
    main()
