# Somme RAG Q&A System

A retrieval-augmented generation (RAG) system that answers questions about the
Battle of the Somme (1916), grounded in primary historical sources — letters,
diaries, and official war records — with every answer traced back to a
specific source document.

## Architecture

```
data/raw/*.txt / *.json      Raw primary source documents + metadata
        |
        v
src/chunking.py               Custom sentence-aware chunking pipeline
        |                     (fixed-size windows w/ overlap, preserves
        |                      source_id, char offsets, doc metadata)
        v
src/vector_store.py           Embedding + vector index
        |                     (pluggable backend: TF-IDF by default,
        |                      swap in sentence-transformers / OpenAI /
        |                      Voyage embeddings for true semantic search)
        v
src/retrieval.py              Top-k semantic retrieval + optional MMR
        |                     re-ranking for source diversity
        v
src/generation.py             Citation-backed answer generation
                               (pluggable backend: free extractive default,
                                or Ollama / Anthropic / OpenAI for fluent
                                generation)
        |
        v
src/pipeline.py                SommeRAG orchestrator tying it together
```

Every chunk retains its `source_id`, document title, author, date, and
document type (letter / diary / official record). The generation step never
answers without at least one retrieved chunk, and every answer is returned
with a **References** list mapping claims back to the exact source and
snippet used — no ungrounded generation.

## Why this stack (and why it's free)

- **Chunking**: pure Python, sentence-aware, no dependencies.
- **Embeddings**: TF-IDF (scikit-learn) by default — runs fully offline, no
  API keys, no model downloads, deterministic. It's a classic sparse
  retrieval method rather than a neural embedding, but it is genuinely
  semantic-ish (captures shared vocabulary/topics) and is a fully honest,
  free baseline you can point to and explain. Swap in
  `sentence-transformers` (all-MiniLM-L6-v2) for dense neural embeddings the
  moment you have general internet access to Hugging Face — the
  `EmbeddingBackend` interface makes this a one-file change
  (`src/vector_store.py`).
- **Generation**: defaults to a free, local **extractive** backend (no LLM
  call at all — it composes an answer directly from the retrieved,
  citation-tagged sentences). This means the whole pipeline runs end-to-end
  with zero cost and zero API keys. Two optional backends are included for
  when you want more fluent prose:
  - `ollama` — free, runs a local open-source LLM (e.g. `llama3.2`) on your
    own machine via [Ollama](https://ollama.com).
  - `anthropic` — uses the Claude API if you have a key (paid).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Build the index from data/raw/
python ingest.py

# 2. Ask a question
python cli.py "What happened on the first day of the attack?"
python cli.py "How did soldiers describe the mud at the Somme?" --backend ollama
```

## The 20-source corpus

`data/raw/` ships with a handful of **clearly labeled placeholder**
documents so the pipeline runs out of the box and you can see chunking +
citations working immediately.

**`SOURCES.md` is the real deliverable for sourcing**: it lists 20 genuine,
freely accessible primary sources (official despatches, soldiers' diaries
and letters, war records) held by the Library of Congress, Imperial War
Museum, Australian War Memorial, National Library of Scotland, and the
WWI Document Archive, with direct links. Download the text/PDF for each,
save it as a `.txt` file in `data/raw/` following the header format shown
in `data/raw/_TEMPLATE.txt`, and re-run `ingest.py` to rebuild the index
against the real corpus.

## Project layout

```
somme-rag/
├── README.md
├── SOURCES.md              20 real primary sources to ingest
├── requirements.txt
├── ingest.py                CLI: build the vector index
├── cli.py                   CLI: ask a question
├── data/raw/                 Source .txt files (one per document)
├── index/                    Built index (created by ingest.py)
└── src/
    ├── chunking.py
    ├── vector_store.py
    ├── retrieval.py
    ├── generation.py
    └── pipeline.py
```
