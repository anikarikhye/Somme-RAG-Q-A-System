#!/usr/bin/env python3
"""Ask a question against the built index."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import SommeRAG
from src.retrieval import retrieve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--index-path", default="index/store.pkl")
    ap.add_argument("--backend", default="extractive", choices=["extractive", "ollama", "anthropic"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ollama-model", default="llama3.2")
    args = ap.parse_args()

    rag = SommeRAG(generation_backend=args.backend,
                    **({"model": args.ollama_model} if args.backend == "ollama" else {}))
    rag.load_index(args.index_path)

    answer = rag.ask(args.question, top_k=args.top_k)
    print(answer.format())


if __name__ == "__main__":
    main()
