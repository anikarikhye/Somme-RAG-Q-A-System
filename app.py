#!/usr/bin/env python3
"""Streamlit web app for the Somme RAG Q&A archive."""
from __future__ import annotations

import html
import os
import re
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.pipeline import SommeRAG
from src.retrieval import retrieve
from src.vector_store import VectorStore

DATA_DIR = "data/raw"
INDEX_PATH = "index/store.pkl"
BACKEND = "bm25"
TOP_K = 5
USE_MMR = False

EXAMPLES = [
    "When was Liveing's platoon due to start its attack?",
    "What did people call the statue on top of Albert's church?",
    "How many casualties did Palmer think the tanks prevented?",
]

_PAGE_NUM_RE = re.compile(r"\[\s*(?:p{1,2}\.\s*)?\d+\s*\]", re.IGNORECASE)
_TRAILING_CITE_RE = re.compile(r"(\s+\[\d+\])\s*$")
_CITE_BADGE_RE = re.compile(r"\[(\d+)\]$")

ARCHIVE_CSS = """
<style>
:root {
    --paper: #F4EFE4;
    --paper-card: #FAF6EE;
    --paper-deep: #EAE1CE;
    --ink: #241E18;
    --ink-muted: #5F5346;
    --rule: #D6CBB6;
    --poppy: #9B3A33;
    --poppy-dark: #7A2B25;
    --serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

.stApp {
    background-color: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
}

.block-container {
    max-width: 760px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* Hide Streamlit chrome clutter while keeping layout clean */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
}

/* Centred archival header */
.archive-header {
    text-align: center;
    padding: 0.5rem 0 1.4rem 0;
    margin-bottom: 1.4rem;
    border-bottom: 1px solid var(--rule);
}

.archive-eyebrow {
    font-family: var(--sans);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--poppy);
    margin: 0 0 0.55rem 0;
}

.archive-title {
    font-family: var(--serif);
    font-size: 2.25rem;
    font-weight: 700;
    line-height: 1.18;
    letter-spacing: -0.01em;
    color: var(--ink);
    margin: 0;
}

.archive-rule {
    width: 48px;
    height: 2px;
    background-color: var(--poppy);
    margin: 0.9rem auto;
}

.archive-subtitle {
    font-family: var(--sans);
    font-size: 1rem;
    line-height: 1.55;
    color: var(--ink-muted);
    max-width: 540px;
    margin: 0 auto;
}

/* Section headings */
.section-label {
    font-family: var(--serif);
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--ink);
    margin: 1.6rem 0 0.65rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--rule);
}

.examples-label {
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin: 0.9rem 0 0.45rem 0;
}

/* Text input styling */
div[data-testid="stTextInput"] label p {
    font-family: var(--serif);
    font-size: 1rem;
    font-weight: 600;
    color: var(--ink);
}

div[data-testid="stTextInput"] input {
    background-color: var(--paper-card);
    color: var(--ink);
    border: 1px solid var(--rule);
    border-radius: 4px;
    font-family: var(--sans);
    font-size: 1rem;
    padding: 0.65rem 0.85rem;
}

div[data-testid="stTextInput"] input:focus {
    border-color: var(--poppy);
    box-shadow: 0 0 0 1px var(--poppy);
}

/* Buttons: primary Ask button */
div[data-testid="stButton"] > button[kind="primary"] {
    background-color: var(--poppy);
    color: #FAF6EE;
    border: 1px solid var(--poppy);
    border-radius: 4px;
    font-family: var(--sans);
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    padding: 0.55rem 1.8rem;
    margin-top: 0.35rem;
}

div[data-testid="stButton"] > button[kind="primary"]:hover {
    background-color: var(--poppy-dark);
    border-color: var(--poppy-dark);
    color: #FAF6EE;
}

/* Buttons: secondary example question buttons (always show full wrapped text) */
div[data-testid="stButton"] > button[kind="secondary"] {
    background-color: var(--paper-card);
    color: var(--ink);
    border: 1px solid var(--rule);
    border-radius: 4px;
    font-family: var(--sans);
    font-size: 0.95rem;
    line-height: 1.45;
    text-align: left;
    justify-content: flex-start;
    white-space: normal;
    word-break: normal;
    height: auto;
    min-height: 0;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.25rem;
}

div[data-testid="stButton"] > button[kind="secondary"] p {
    white-space: normal;
    text-align: left;
    margin: 0;
}

div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: var(--poppy);
    background-color: var(--paper-deep);
    color: var(--ink);
}

/* Answer card */
.answer-card {
    background-color: var(--paper-deep);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.6rem;
}

.answer-intro {
    font-family: var(--sans);
    font-size: 0.85rem;
    color: var(--ink-muted);
    margin: 0 0 0.65rem 0;
}

.answer-list {
    list-style: none;
    padding: 0;
    margin: 0;
}

.answer-list li {
    font-family: var(--sans);
    font-size: 0.98rem;
    line-height: 1.62;
    color: var(--ink);
    padding: 0.38rem 0;
    border-top: 1px solid rgba(214, 203, 182, 0.7);
}

.answer-list li:first-child {
    border-top: none;
    padding-top: 0;
}

.answer-plain {
    font-family: var(--sans);
    font-size: 0.98rem;
    line-height: 1.62;
    color: var(--ink);
    margin: 0;
}

.cite-badge {
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--poppy);
    margin-left: 0.25rem;
    white-space: nowrap;
}

/* Result passage cards */
.source-card {
    background-color: var(--paper-card);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.9rem;
}

.source-card.best-match {
    border-left: 4px solid var(--poppy);
    box-shadow: 0 2px 8px rgba(36, 30, 24, 0.06);
    padding: 1.25rem 1.35rem;
}

.card-badges {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
}

.best-badge {
    font-family: var(--sans);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #FAF6EE;
    background-color: var(--poppy);
    padding: 0.2rem 0.55rem;
    border-radius: 2px;
}

.tag-badge {
    font-family: var(--sans);
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--poppy);
}

.card-title {
    font-family: var(--serif);
    font-size: 1.18rem;
    font-weight: 700;
    line-height: 1.3;
    color: var(--ink);
    margin: 0 0 0.22rem 0;
}

.card-meta {
    font-family: var(--sans);
    font-size: 0.87rem;
    line-height: 1.45;
    color: var(--ink-muted);
    margin: 0 0 0.8rem 0;
}

.card-meta strong {
    color: var(--ink);
    font-weight: 600;
}

.card-excerpt {
    font-family: var(--sans);
    font-size: 0.96rem;
    line-height: 1.66;
    color: var(--ink);
    border-left: 2px solid var(--rule);
    padding-left: 0.9rem;
    margin: 0 0 0.85rem 0;
    overflow-wrap: anywhere;
}

.card-link {
    font-family: var(--sans);
    font-size: 0.85rem;
    margin: 0;
    overflow-wrap: anywhere;
}

.card-link a {
    color: var(--poppy);
    text-decoration: underline;
    text-underline-offset: 2px;
    font-weight: 600;
}

.card-link a:hover {
    color: var(--poppy-dark);
}

/* Expander styling */
div[data-testid="stExpander"] {
    background-color: transparent;
    border: 1px solid var(--rule);
    border-radius: 4px;
    margin-top: 0.4rem;
}

div[data-testid="stExpander"] summary {
    font-family: var(--serif);
    font-size: 1rem;
    font-weight: 600;
    color: var(--ink);
    background-color: var(--paper-deep);
}

div[data-testid="stExpander"] summary:hover {
    color: var(--poppy);
}

/* Subtle footer note */
.archive-footer {
    text-align: center;
    font-family: var(--sans);
    font-size: 0.78rem;
    color: var(--ink-muted);
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--rule);
}

/* Phone responsiveness */
@media (max-width: 640px) {
    .block-container {
        padding-top: 1.3rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .archive-title {
        font-size: 1.7rem;
    }

    .archive-subtitle {
        font-size: 0.94rem;
    }

    .answer-card,
    .source-card,
    .source-card.best-match {
        padding: 0.95rem 1rem;
    }

    .card-excerpt {
        font-size: 0.94rem;
        padding-left: 0.7rem;
    }

    div[data-testid="stButton"] > button[kind="primary"] {
        width: 100%;
    }
}
</style>
"""


def _clean_page_markers(text: str) -> str:
    """Remove bracketed page numbers like [64] and tidy spacing."""
    cleaned = _PAGE_NUM_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?\)\]])", r"\1", cleaned)
    cleaned = re.sub(r"([\(\[]) +", r"\1", cleaned)
    return cleaned.strip()


def strip_page_numbers(text: str, preserve_trailing_citations: bool = False) -> str:
    """Clean bracketed page numbers from displayed text.

    When preserve_trailing_citations is True, keeps end-of-line citation tags
    such as ``[1]`` emitted by the extractive answer generator.
    """
    if not preserve_trailing_citations:
        return _clean_page_markers(text)

    lines = []
    for line in text.splitlines():
        match = _TRAILING_CITE_RE.search(line)
        if match:
            lines.append(_clean_page_markers(line[: match.start()]) + match.group(1))
        else:
            lines.append(_clean_page_markers(line))
    return "\n".join(lines)


def _safe_url(url: str) -> str | None:
    cleaned = (url or "").strip()
    if cleaned.lower().startswith(("http://", "https://")):
        return cleaned
    return None


def _render_answer_card(answer_text: str) -> str:
    cleaned = strip_page_numbers(answer_text, preserve_trailing_citations=True)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return '<div class="answer-card"><p class="answer-plain">No answer returned.</p></div>'

    intro = ""
    bullets: list[str] = []
    plain: list[str] = []

    for ln in lines:
        if ln.startswith("- "):
            body = ln[2:].strip()
            cite_match = _CITE_BADGE_RE.search(body)
            if cite_match:
                sentence = html.escape(body[: cite_match.start()].strip())
                badge = f'<span class="cite-badge">[{html.escape(cite_match.group(1))}]</span>'
                bullets.append(f"<li>{sentence} {badge}</li>")
            else:
                bullets.append(f"<li>{html.escape(body)}</li>")
        elif not bullets and not intro and ln.endswith(":"):
            intro = ln
        else:
            plain.append(ln)

    parts = ['<div class="answer-card">']
    if intro:
        parts.append(f'<p class="answer-intro">{html.escape(intro)}</p>')
    if bullets:
        parts.append('<ul class="answer-list">' + "".join(bullets) + "</ul>")
    for p in plain:
        parts.append(f'<p class="answer-plain">{html.escape(p)}</p>')
    parts.append("</div>")
    return "\n".join(parts)


def _render_source_card(ref, passage_text: str, is_best: bool = False) -> str:
    card_cls = "source-card best-match" if is_best else "source-card"
    badges = []
    if is_best:
        badges.append('<span class="best-badge">Best match</span>')
    badges.append(f'<span class="tag-badge">{html.escape(ref.tag)}</span>')

    doc_type_label = ref.doc_type.replace("_", " ").title()
    meta_html = (
        f"<strong>{html.escape(ref.author)}</strong> · "
        f"{html.escape(ref.date)} · {html.escape(doc_type_label)}"
    )
    excerpt = html.escape(strip_page_numbers(passage_text))

    url = _safe_url(ref.source_url)
    link_html = (
        f'<p class="card-link"><a href="{html.escape(url, quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">View original source ↗</a></p>'
        if url
        else ""
    )

    return (
        f'<article class="{card_cls}">'
        f'<div class="card-badges">{"".join(badges)}</div>'
        f'<h3 class="card-title">{html.escape(ref.title)}</h3>'
        f'<p class="card-meta">{meta_html}</p>'
        f'<p class="card-excerpt">{excerpt}</p>'
        f"{link_html}"
        f"</article>"
    )


@st.cache_resource(show_spinner="Loading archive index...")
def load_rag() -> SommeRAG:
    """Load the BM25 index, or build it automatically if missing or outdated."""
    rag = SommeRAG(embedding_backend=BACKEND, generation_backend="extractive")
    needs_build = not os.path.exists(INDEX_PATH)

    if not needs_build:
        store = VectorStore.load(INDEX_PATH)
        if store.backend_name == BACKEND:
            rag.store = store
        else:
            needs_build = True

    if needs_build:
        with st.spinner("Building search index from primary sources..."):
            rag.ingest(DATA_DIR)
            os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
            rag.save_index(INDEX_PATH)

    return rag


def _select_example(question: str) -> None:
    st.session_state["question_input"] = question
    st.session_state["run_query"] = True


def main() -> None:
    st.set_page_config(page_title="The Battle of the Somme — Primary Source Archive", layout="centered")
    st.markdown(ARCHIVE_CSS, unsafe_allow_html=True)

    rag = load_rag()
    num_sources = len({c.source_id for c in rag.store.chunks})

    st.markdown(
        f"""
        <header class="archive-header">
            <p class="archive-eyebrow">Primary Source Archive · 1916</p>
            <h1 class="archive-title">The Battle of the Somme</h1>
            <div class="archive-rule"></div>
            <p class="archive-subtitle">
                Search {num_sources} wartime letters, diaries, despatches and eyewitness accounts —
                every answer drawn directly from the original text.
            </p>
        </header>
        """,
        unsafe_allow_html=True,
    )

    question = st.text_input(
        "Ask a question",
        key="question_input",
        placeholder="e.g. How long was the barrage meant to last?",
    )
    ask_clicked = st.button("Ask", type="primary")

    st.markdown('<p class="examples-label">Try an example question</p>', unsafe_allow_html=True)
    for i, example in enumerate(EXAMPLES):
        st.button(
            example,
            key=f"example_{i}",
            on_click=_select_example,
            args=(example,),
            use_container_width=True,
        )

    should_run = ask_clicked or st.session_state.pop("run_query", False)
    if should_run:
        cleaned = question.strip()
        if not cleaned:
            st.info("Please enter a question about the Battle of the Somme, or select one of the examples above.")
        else:
            scored = retrieve(rag.store, cleaned, top_k=TOP_K, use_mmr=USE_MMR)
            answer = rag.generator.generate(cleaned, scored)

            st.markdown('<h2 class="section-label">Answer</h2>', unsafe_allow_html=True)
            st.markdown(_render_answer_card(answer.text), unsafe_allow_html=True)

            if answer.references:
                st.markdown('<h2 class="section-label">Retrieved Passages</h2>', unsafe_allow_html=True)
                best_ref, best_sc = answer.references[0], scored[0]
                st.markdown(
                    _render_source_card(best_ref, best_sc.chunk.text, is_best=True),
                    unsafe_allow_html=True,
                )

                rest = list(zip(answer.references[1:], scored[1:]))
                if rest:
                    label = f"Other matching passages ({len(rest)})"
                    with st.expander(label, expanded=False):
                        for ref, sc in rest:
                            st.markdown(
                                _render_source_card(ref, sc.chunk.text, is_best=False),
                                unsafe_allow_html=True,
                            )

    st.markdown(
        '<p class="archive-footer">Indexed with BM25 keyword search · Extractive citations from primary sources</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
