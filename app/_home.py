"""
InsightPDF — Intelligent PDF Search & Answers
Main Streamlit UI component (imported by app/ui.py entry point).
"""

from __future__ import annotations

import sys
from pathlib import Path
# Add project root to sys.path to support absolute imports under streamlit
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import base64
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st
from app.config import cfg
from app.llm import is_api_key_available
from app.models import RagAnswer, SearchResult
from app.rag import answer_question
from app.upload import ingest_upload
from app.vector_store import SourceInfo, get_collection_info, list_sources

# Resolve data directory relative to this file's project root so it works
# regardless of the working directory used to launch Streamlit.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = cfg.data_dir if cfg.data_dir.is_absolute() else _PROJECT_ROOT / cfg.data_dir
_UI_STATE_DIR = _PROJECT_ROOT / ".ragops_ui"
_HISTORY_PATH = _UI_STATE_DIR / "history.json"
_PREFERENCES_PATH = _UI_STATE_DIR / "preferences.json"

_MONITORING_LOG = _PROJECT_ROOT / "monitoring" / "queries.jsonl"


def _log_query(
    question: str,
    rag_result: "RagAnswer",
    collection: str,
) -> None:
    """Append a query record to the monitoring log (best-effort, never raises)."""
    try:
        _MONITORING_LOG.parent.mkdir(parents=True, exist_ok=True)
        n_chunks = len(rag_result.contexts)
        avg_score = (
            sum(c.score for c in rag_result.contexts) / n_chunks if n_chunks else 0.0
        )
        # Extract top-1, top-2, top-3 scores from retrieved chunks.
        top_1_score = rag_result.contexts[0].score if n_chunks >= 1 else 0.0
        top_2_score = rag_result.contexts[1].score if n_chunks >= 2 else 0.0
        top_3_score = rag_result.contexts[2].score if n_chunks >= 3 else 0.0

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "n_chunks_retrieved": n_chunks,
            "top_1_score": round(top_1_score, 4),
            "top_2_score": round(top_2_score, 4),
            "top_3_score": round(top_3_score, 4),
            "avg_score": round(avg_score, 4),
            "latency_ms": rag_result.metadata.get("latency_ms", 0),
            "collection": collection,
            "session_id": rag_result.metadata.get("session_id"),
            "has_answer": not rag_result.metadata.get("retrieval_only", False),
            "top_k": rag_result.metadata.get("retrieval_top_k"),
            "score_threshold": rag_result.metadata.get("score_threshold"),
            "chunk_size": rag_result.metadata.get("chunk_size"),
            "chunk_overlap": rag_result.metadata.get("chunk_overlap"),
        }
        with open(_MONITORING_LOG, "a") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception:
        pass  # monitoring must never break the UI


# ── Model pre-warm ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialising…")
def _warm_embedding_model():
    from app.embedding import get_model
    return get_model()


_warm_embedding_model()


# ── Design system ─────────────────────────────────────────────────────────────

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/*
 * Design tokens (dark theme)
 * --bg-base:       #07070f   page background
 * --bg-surface:    #0d0d1c   cards, chunk cards
 * --bg-sidebar:    #0b0b16   sidebar
 * --text-primary:  #e2e8f0   ~12:1 contrast on --bg-base
 * --text-secondary:#cbd5e1   ~7.5:1 — body copy, descriptions
 * --text-muted:    #8a98b0   ~5.2:1 — section labels, meta
 * --text-subtle:   #6e7d92   ~3.8:1 — decorative labels only, never body
 * --accent:        #6366f1
 */

/* ── Base ──────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: #07070f !important;
}
[data-testid="stMain"] {
    background: #07070f !important;
}
.main .block-container {
    padding: 0.5rem 3rem 4rem !important;
    max-width: 860px !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] {
    display: none !important;
    height: 0 !important;
}
[data-testid="stAppViewContainer"] {
    margin-top: 0 !important;
}

/* ── Sidebar always visible — no toggle ───────────────────────── */
/* Override Streamlit's transform-based collapse so the sidebar is
   permanently open. Hide every collapse/expand button. */
[data-testid="stSidebar"] {
    transform: none !important;
    min-width: 21rem !important;
    width: 21rem !important;
    visibility: visible !important;
    display: block !important;
}
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebar"] button[kind="header"] {
    display: none !important;
}

/* ── Sidebar Navigation Menu (Multipage Menu Fix) ─────────────────── */
[data-testid="stSidebarNav"] {
    background-color: transparent !important;
    padding-top: 1.0rem !important;
    padding-bottom: 1.0rem !important;
}
[data-testid="stSidebarNav"] ul {
    padding-left: 0 !important;
    list-style: none !important;
}
[data-testid="stSidebarNav"] li {
    padding: 0 !important;
    margin: 0.1rem 0.5rem !important;
}
/* Style only the actual link anchor tags */
[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNavItems"] a,
section[data-testid="stSidebar"] ul li a {
    color: #cbd5e1 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.3rem 0.6rem !important;
    border-radius: 6px !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.45rem !important;
    text-decoration: none !important;
    transition: background 0.15s ease, color 0.15s ease !important;
    white-space: nowrap !important;
}
/* Style the inner span/text elements to prevent double padding or flex distortion */
[data-testid="stSidebarNav"] a span,
[data-testid="stSidebarNav"] a p,
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavLink"] p,
[data-testid="stSidebarNavItems"] a span,
section[data-testid="stSidebar"] ul li a span,
section[data-testid="stSidebar"] ul li a p {
    color: inherit !important;
    font-size: 0.85rem !important;
    font-weight: inherit !important;
    padding: 0 !important;
    margin: 0 !important;
    display: inline-block !important;
    text-decoration: none !important;
}
[data-testid="stSidebarNav"] a:hover,
[data-testid="stSidebarNavItems"] a:hover,
section[data-testid="stSidebar"] ul li a:hover {
    background: rgba(99, 102, 241, 0.12) !important;
    color: #a5b4fc !important;
}
[data-testid="stSidebarNav"] a[class*="active"],
[data-testid="stSidebarNavItems"] a[class*="active"],
section[data-testid="stSidebar"] ul li a[class*="active"],
section[data-testid="stSidebar"] ul li a[aria-current="page"],
[aria-current="page"] {
    background: rgba(99, 102, 241, 0.22) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-left: 3px solid #6366f1 !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.1) !important;
}
[data-testid="stSidebarNav"] a svg,
[data-testid="stSidebarNavItems"] a svg,
section[data-testid="stSidebar"] ul li a svg {
    fill: currentColor !important;
    color: inherit !important;
    width: 0.95rem !important;
    height: 0.95rem !important;
    flex-shrink: 0 !important;
}

/* ── Sidebar ───────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0b0b16 !important;
    border-right: 1px solid rgba(99,102,241,0.35) !important;
}
/* Close button inside the open sidebar */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] button[aria-label="Close sidebar"],
[data-testid="stSidebar"] [data-testid="baseButton-headerNoPadding"] {
    color: #6366f1 !important;
    opacity: 1 !important;
    visibility: visible !important;
}
[data-testid="stSidebar"] > div { padding-top: 0.5rem !important; }

[data-testid="stSidebar"] h1 {
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: #6366f1 !important;
    margin-bottom: 1.25rem !important;
}

/* Slider / generic labels — was #64748b (~3:1 fail on #0b0b16) */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSlider label {
    color: #8a9ab0 !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}

/* Slider filled track */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #6366f1 !important;
    border-color: #6366f1 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div:nth-child(5) {
    background: #6366f1 !important;
}

/* Checkbox */
[data-testid="stCheckbox"] label {
    color: #cbd5e1 !important;
    font-size: 0.98rem !important;
    font-weight: 400 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}

/* Code block in sidebar */
[data-testid="stSidebar"] [data-testid="stCode"] {
    background: #111120 !important;
    border: 1px solid #1e1e38 !important;
    border-radius: 8px !important;
    font-size: 0.9rem !important;
}

/* Divider */
[data-testid="stSidebar"] hr {
    border-color: #1a1a2e !important;
    margin: 1.25rem 0 !important;
}

/* Caption — was #374151 (~2.1:1 fail) */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #8a98b0 !important;
    font-size: 0.88rem !important;
    line-height: 1.8 !important;
}
/* Caption inline code — was #4b5563 (~2.5:1 fail) */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code {
    color: #a5b4fc !important;
    background: transparent !important;
    font-size: 0.88rem !important;
}

/* Success / warning in sidebar */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 10px !important;
    font-size: 0.92rem !important;
    padding: 0.6rem 0.9rem !important;
}

/* ── Main: text input ──────────────────────────────────────────── */
[data-testid="stTextInput"] input {
    background: #10101e !important;
    border: 1.5px solid #1c1c30 !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.05rem !important;
    padding: 0.8rem 1.1rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    caret-color: #6366f1 !important;
}
/* Placeholder — was #2d2d4a (near-invisible on #10101e) */
[data-testid="stTextInput"] input::placeholder { color: #454870 !important; }
[data-testid="stTextInput"] input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.18) !important;
    outline: none !important;
}

/* ── Primary button ────────────────────────────────────────────── */
button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.98rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    box-shadow: 0 4px 24px rgba(99,102,241,0.35) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 32px rgba(99,102,241,0.45) !important;
}
button[kind="primary"]:active { transform: translateY(0) !important; }
button[kind="primary"]:focus-visible {
    outline: 2px solid #a5b4fc !important;
    outline-offset: 2px !important;
}

/* Secondary button — was #64748b color (~3:1 fail), #1e1e30 border (invisible) */
button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid #2a2a42 !important;
    border-radius: 10px !important;
    color: #cbd5e1 !important;
    font-size: 0.9rem !important;
    transition: border-color 0.15s ease, color 0.15s ease !important;
}
button[kind="secondary"]:hover {
    border-color: rgba(99,102,241,0.35) !important;
    color: #a5b4fc !important;
}
button[kind="secondary"]:focus-visible {
    outline: 2px solid #6366f1 !important;
    outline-offset: 2px !important;
}

/* ── Spinner ───────────────────────────────────────────────────── */
[data-testid="stSpinner"] { color: #6366f1 !important; }
[data-testid="stSpinner"] svg { color: #6366f1 !important; }

/* ── Expander — was #475569 (~2.5:1 fail) ─────────────────────── */
[data-testid="stExpander"] {
    background: #0d0d1c !important;
    border: 1px solid #1a1a2e !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: #cbd5e1 !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
}

/* ── Info / error / warning ────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    font-size: 0.92rem !important;
}

/* ── Mode selector (sidebar radio) ────────────────────────── */
[data-testid="stRadio"] > label {
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: #6366f1 !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stRadio"] > div {
    gap: 0.4rem !important;
}
[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.98rem !important;
    font-weight: 500 !important;
    color: #cbd5e1 !important;
}

/* ── Custom component classes ──────────────────────────────────── */

/* Hero */
.rag-hero {
    padding: 0.75rem 0 1.5rem;
    border-bottom: 1px solid #111120;
    margin-bottom: 1.5rem;
}
.rag-wordmark {
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    background: linear-gradient(120deg, #e2e8f0 0%, #c7d2fe 55%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 0.5rem;
}
.rag-tagline {
    color: #8a98b0;
    font-size: 0.95rem;
    font-weight: 400;
    line-height: 1.4;
}

/* Search area hint — was #1e1e35 (invisible) */
.search-hint {
    color: #4e5d78;
    font-size: 0.82rem;
    margin-top: 0.5rem;
    text-align: right;
    font-style: italic;
}

/* Answer card */
.answer-card {
    background: linear-gradient(145deg, #0f0f1e 0%, #0b0b17 100%);
    border: 1px solid rgba(99,102,241,0.22);
    border-radius: 18px;
    padding: 1.75rem 1.875rem;
    margin: 1.5rem 0 1rem;
    box-shadow:
        0 1px 0 0 rgba(255,255,255,0.04) inset,
        0 12px 48px rgba(0,0,0,0.45);
    position: relative;
}
.answer-card::before {
    content: '';
    position: absolute;
    inset: 0;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(99,102,241,0.04), transparent 60%);
    pointer-events: none;
}
.answer-eyebrow {
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(99,102,241,0.15);
}
.answer-label-text {
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6366f1;
}
.answer-body {
    color: #cbd5e1;
    font-size: 1.05rem;
    line-height: 1.8;
    font-weight: 400;
}
.answer-body p { margin: 0 0 0.8em; }
.answer-body p:last-child { margin-bottom: 0; }
.answer-body strong { color: #e2e8f0; font-weight: 600; }
.answer-body em { color: #94a3b8; }
.answer-body code {
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 5px;
    color: #a5b4fc;
    font-size: 0.92em;
    padding: 0.1em 0.4em;
}
.answer-body pre {
    background: #0a0a16;
    border: 1px solid #1a1a2e;
    border-radius: 10px;
    padding: 1rem;
    overflow-x: auto;
}
.answer-body ul, .answer-body ol {
    padding-left: 1.4em;
    margin: 0.5em 0;
}
.answer-body li { margin-bottom: 0.3em; }
.answer-body h1, .answer-body h2, .answer-body h3 {
    color: #e2e8f0;
    font-weight: 600;
    margin: 1em 0 0.4em;
    line-height: 1.3;
}
.answer-body h1 { font-size: 1.3rem; }
.answer-body h2 { font-size: 1.2rem; }
.answer-body h3 { font-size: 1.1rem; }

/* Citations — title was #374151 (~2.1:1 fail) */
.citations-section {
    margin-top: 1.1rem;
    padding-top: 1.1rem;
    border-top: 1px solid rgba(255,255,255,0.05);
}
.citations-title {
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #8a98b0;
    margin-bottom: 0.6rem;
}
.citations-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.cit-chip {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 7px;
    color: #818cf8;
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.25rem 0.65rem;
    white-space: nowrap;
}

/* Chunks header — title+count were both invisible on dark */
.chunks-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 2rem 0 1rem;
}
.chunks-title {
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #8a98b0;
}
.chunks-count {
    background: #0f0f1c;
    border: 1px solid #1e1e38;
    border-radius: 6px;
    color: #7a8698;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.15rem 0.5rem;
}

/* Chunk card */
.chunk-card {
    background: #0d0d1c;
    border: 1px solid #151528;
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s ease;
}
.chunk-card:hover { border-color: rgba(99,102,241,0.28); }

.chunk-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.7rem;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.chunk-left { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
/* Rank — was #2d2d4a (near-invisible) */
.chunk-rank {
    color: #5e6d88;
    font-size: 0.92rem;
    font-weight: 700;
    min-width: 1.5rem;
}
/* File badge — was #475569 (~2.5:1 fail) */
.chunk-file {
    background: rgba(255,255,255,0.05);
    border-radius: 5px;
    color: #8492a8;
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.18rem 0.55rem;
    max-width: 220px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
/* Page badge — was #374151 (~2.1:1 fail) */
.chunk-page {
    background: rgba(255,255,255,0.03);
    border-radius: 5px;
    color: #6e7d92;
    font-size: 0.88rem;
    padding: 0.18rem 0.45rem;
}
.chunk-score {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-shrink: 0;
}
.chunk-score-bar {
    width: 64px;
    height: 3px;
    background: #1a1a30;
    border-radius: 99px;
    overflow: hidden;
    position: relative;
}
.chunk-score-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.3s ease;
}
.chunk-score-val {
    font-size: 0.88rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    min-width: 2.5rem;
    text-align: right;
}
/* CRITICAL FIX: chunk text was dark-on-dark — completely unreadable */
.chunk-text-preview {
    color: #a8b8cc;
    font-size: 0.98rem;
    line-height: 1.65;
    padding-left: 0.65rem;
    border-left: 2px solid #1e1e38;
    margin-top: 0.25rem;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.chunk-text-full {
    color: #a8b8cc;
    font-size: 0.98rem;
    line-height: 1.65;
    padding-left: 0.65rem;
    border-left: 2px solid #1e1e38;
    margin-top: 0.25rem;
}

.empty-state {
    padding: 2.5rem 0;
    border-top: 1px solid #151528;
}
.empty-state-text {
    font-size: 0.98rem;
    color: #5a6b82;
    line-height: 1.6;
}
.idle-hint {
    margin-top: 2rem;
    padding-top: 1.5rem;
    border-top: 1px solid #111120;
    font-size: 0.98rem;
    color: #3d4f68;
    line-height: 1.6;
}
.idle-hint strong { color: #6366f1; font-weight: 500; }

/* Retrieval-only banner */
.retrieval-only-banner {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 10px;
    color: #d97706;
    font-size: 0.92rem;
    padding: 0.7rem 1rem;
    margin-bottom: 0.75rem;
}

/* ── Upload panel ──────────────────────────────────────────── */
.upload-eyebrow {
    margin-bottom: 0.75rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(139,92,246,0.15);
}
.upload-label-text {
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a78bfa;
}
.upload-hint {
    color: #8a98b0;
    font-size: 0.95rem;
    margin-bottom: 1rem;
    line-height: 1.65;
}
.upload-result {
    background: rgba(16,185,129,0.06);
    border: 1px solid rgba(16,185,129,0.2);
    border-radius: 10px;
    color: #34d399;
    font-size: 0.92rem;
    padding: 0.6rem 0.9rem;
    margin-top: 0.5rem;
}
.upload-error {
    background: rgba(239,68,68,0.06);
    border: 1px solid rgba(239,68,68,0.2);
    border-radius: 10px;
    color: #f87171;
    font-size: 0.92rem;
    padding: 0.6rem 0.9rem;
    margin-top: 0.5rem;
}
.upload-empty {
    padding: 2rem 0;
    border-top: 1px solid #151528;
}
.upload-empty-text {
    font-size: 0.98rem;
    color: #5a6b82;
    line-height: 1.6;
}

/* ── Corpus panel (sidebar) ────────────────────────────────── */
.corpus-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}
.corpus-title {
    font-size: 0.92rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #6366f1;
}
.corpus-total {
    background: rgba(99,102,241,0.1);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 5px;
    color: #818cf8;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.1rem 0.45rem;
}
.source-card {
    background: #0d0d1c;
    border: 1px solid #151528;
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    margin-bottom: 0.4rem;
    transition: border-color 0.2s ease;
}
.source-card:hover { border-color: rgba(99,102,241,0.2); }
.source-name {
    color: #cbd5e1;
    font-size: 0.9rem;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 100%;
    display: block;
    margin-bottom: 0.35rem;
    line-height: 1.3;
}
.source-badges {
    display: flex;
    gap: 0.3rem;
    flex-wrap: wrap;
}
/* Source badge — was #374151 (~2.1:1 fail), 0.62rem (~10px) */
.source-badge {
    background: rgba(255,255,255,0.04);
    border-radius: 4px;
    color: #7a8698;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.1rem 0.4rem;
    white-space: nowrap;
}
.source-badge-accent {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.14);
    border-radius: 4px;
    color: #818cf8;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.1rem 0.4rem;
    white-space: nowrap;
}
/* Corpus empty — was #1e1e35 (invisible) */
.corpus-empty {
    color: #5a6b82;
    font-size: 0.9rem;
    text-align: center;
    padding: 1rem 0;
}
/* Corpus error — was #4b2020 (dark maroon on dark bg) */
.corpus-error {
    color: #f07272;
    font-size: 0.9rem;
    padding: 0.5rem 0;
}

/* ── Input + button row alignment ──────────────────────────────── */
[data-testid="stTextInput"] input {
    height: 2.75rem !important;
}
/* Align the Ask button vertically with the input */
[data-testid="stColumns"] > div:last-child [data-testid="stButton"] button {
    height: 2.75rem !important;
    margin-top: 0 !important;
}

/* ── Mobile responsive ─────────────────────────────────────────── */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1.5rem 1rem 3rem !important;
    }
    .rag-wordmark { font-size: 1.4rem; }
    .rag-tagline { font-size: 0.8rem; }
    .chunk-file { max-width: 140px; }
    .answer-card { padding: 1.25rem 1.1rem; }
    .chunk-card { padding: 0.9rem 1rem; }
    .chunk-score-bar { width: 40px; }
}

/* ── History rail ─────────────────────────────────────────────── */
.history-rail {
    padding-top: 1.35rem;
    margin-left: 0.5rem;
}
.history-rail-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.85rem;
}
.history-rail-title {
    font-size: 0.92rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #8a98b0;
}
.history-rail-count {
    background: rgba(99,102,241,0.1);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 5px;
    color: #818cf8;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.1rem 0.45rem;
}
.history-empty {
    color: #5a6b82;
    font-size: 0.92rem;
    line-height: 1.55;
    padding-top: 0.35rem;
}
.history-meta {
    color: #6e7d92;
    font-size: 0.82rem;
    margin-top: -0.1rem;
    margin-bottom: 0.4rem;
}
.history-date-group {
    color: #8a98b0;
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin: 1rem 0 0.45rem;
}
</style>
"""


# ── Session state ─────────────────────────────────────────────────────────────

def _ensure_ui_state_dir() -> None:
    _UI_STATE_DIR.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, payload) -> None:
    _ensure_ui_state_dir()
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _load_preferences() -> dict:
    return _read_json(
        _PREFERENCES_PATH,
        {
            "active_session_id": "default",
            "active_history_id": None,
            "score_threshold_course": cfg.score_threshold,
            "score_threshold_user": 0.0,
            "chunk_size_user": cfg.chunk_size,
            "chunk_overlap_user": cfg.chunk_overlap,
        },
    )


def _save_preferences(
    active_session_id: str | None = None,
    active_history_id: str | None = None,
    score_threshold_course: float | None = None,
    score_threshold_user: float | None = None,
    chunk_size_user: int | None = None,
    chunk_overlap_user: int | None = None,
) -> None:
    _write_json(
        _PREFERENCES_PATH,
        {
            "active_session_id": (
                active_session_id if active_session_id is not None
                else st.session_state.get("active_session_id", "default")
            ),
            "active_history_id": active_history_id,
            "score_threshold_course": (
                st.session_state.get("score_threshold_course", cfg.score_threshold)
                if score_threshold_course is None else score_threshold_course
            ),
            "score_threshold_user": (
                st.session_state.get("score_threshold_user", 0.0)
                if score_threshold_user is None else score_threshold_user
            ),
            "chunk_size_user": (
                st.session_state.get("chunk_size_user", cfg.chunk_size)
                if chunk_size_user is None else chunk_size_user
            ),
            "chunk_overlap_user": (
                st.session_state.get("chunk_overlap_user", cfg.chunk_overlap)
                if chunk_overlap_user is None else chunk_overlap_user
            ),
        },
    )


def _load_history() -> list[dict]:
    history = _read_json(_HISTORY_PATH, [])
    if not isinstance(history, list):
        return []

    # Migrate old history entries without session_id
    for entry in history:
        if "session_id" not in entry:
            entry["session_id"] = "default"

    return history


def _save_history(history: list[dict]) -> None:
    _write_json(_HISTORY_PATH, history[:50])


def _set_active_history(entry_id: str | None) -> None:
    st.session_state.active_history_id = entry_id
    _save_preferences(active_history_id=entry_id)


def _queue_question_input(value: str) -> None:
    st.session_state.pending_question_input = value


def _sync_question_input() -> None:
    pending = st.session_state.get("pending_question_input")
    if pending is not None:
        st.session_state.question_input = pending
        st.session_state.pending_question_input = None


def _clear_active_answer() -> None:
    st.session_state.last_question = ""
    st.session_state.last_collection = ""
    st.session_state.last_session_id = ""
    st.session_state.last_rag_result = None
    _queue_question_input("")
    _set_active_history(None)


def _activate_history_entry(entry: dict) -> None:
    st.session_state.last_question = entry["question"]
    st.session_state.last_collection = entry["collection"]
    st.session_state.last_session_id = entry.get("session_id", "default")
    st.session_state.last_rag_result = RagAnswer.model_validate(entry["rag_result"])
    _queue_question_input(entry["question"])
    _set_active_history(entry["id"])


def _append_history_entry(question: str, collection: str, rag_result: RagAnswer, session_id: str | None = None) -> None:
    active_session_id = session_id or st.session_state.get("active_session_id")
    entry = {
        "id": str(uuid4()),
        "question": question,
        "collection": collection,
        "session_id": active_session_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "rag_result": rag_result.model_dump(),
    }
    history = [entry] + [
        item
        for item in st.session_state.history
        if (
            item.get("question") != question
            or item.get("collection") != collection
            or item.get("session_id") != active_session_id
        )
    ]
    history = history[:50]
    st.session_state.history = history
    _save_history(history)
    st.session_state.last_question = entry["question"]
    st.session_state.last_collection = entry["collection"]
    st.session_state.last_session_id = entry["session_id"]
    st.session_state.last_rag_result = RagAnswer.model_validate(entry["rag_result"])
    _set_active_history(entry["id"])


def _delete_history_entry(entry_id: str) -> None:
    history = [
        entry for entry in st.session_state.history
        if entry.get("id") != entry_id
    ]
    st.session_state.history = history
    _save_history(history)

    if st.session_state.active_history_id == entry_id:
        if history:
            _activate_history_entry(history[0])
        else:
            _clear_active_answer()


def _delete_history_for_collection(collection: str, session_id: str | None = None) -> None:
    session_id = session_id or st.session_state.get("active_session_id")
    remaining = [
        entry for entry in st.session_state.history
        if not (entry.get("collection") == collection and entry.get("session_id") == session_id)
    ]
    st.session_state.history = remaining
    _save_history(remaining)

    if st.session_state.last_collection == collection and st.session_state.get("active_session_id") == session_id:
        replacement = next((entry for entry in remaining if entry.get("collection") == collection and entry.get("session_id") == session_id), None)
        if replacement:
            _activate_history_entry(replacement)
        else:
            _clear_active_answer()


def _delete_history_for_session(session_id: str) -> None:
    remaining = [
        entry for entry in st.session_state.history
        if entry.get("session_id") != session_id
    ]
    st.session_state.history = remaining
    _save_history(remaining)

    if st.session_state.get("active_history_id") and not any(
        entry.get("id") == st.session_state.active_history_id for entry in remaining
    ):
        _clear_active_answer()


def _history_date_label(entry: dict) -> str:
    raw = entry.get("created_at", "")
    try:
        return datetime.fromisoformat(raw).strftime("%d.%m.%Y")
    except ValueError:
        return "Unknown date"


def _init_session_state() -> None:
    """Initialise UI state used to persist answers across Streamlit reruns."""
    prefs = _load_preferences()
    history = _load_history()

    st.session_state.setdefault("history", history)
    st.session_state.setdefault("active_session_id", prefs.get("active_session_id", "default"))
    st.session_state.setdefault("active_history_id", prefs.get("active_history_id"))
    st.session_state.setdefault("score_threshold_course", prefs.get("score_threshold_course", cfg.score_threshold))
    st.session_state.setdefault("score_threshold_user", prefs.get("score_threshold_user", 0.0))
    st.session_state.setdefault("chunk_size_user", prefs.get("chunk_size_user", cfg.chunk_size))
    st.session_state.setdefault("chunk_overlap_user", prefs.get("chunk_overlap_user", cfg.chunk_overlap))
    st.session_state.setdefault("history_search", "")
    st.session_state.setdefault("last_question", "")
    st.session_state.setdefault("last_collection", "")
    st.session_state.setdefault("last_session_id", "")
    st.session_state.setdefault("last_rag_result", None)
    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("pending_question_input", None)

    # Sync active session to config
    cfg.set_active_session(st.session_state.active_session_id)

    if st.session_state.active_history_id:
        for entry in st.session_state.history:
            if entry.get("id") == st.session_state.active_history_id:
                st.session_state.last_question = entry["question"]
                st.session_state.last_collection = entry["collection"]
                st.session_state.last_session_id = entry.get("session_id", "default")
                st.session_state.last_rag_result = RagAnswer.model_validate(entry["rag_result"])
                break

    if (
        not st.session_state.question_input
        and st.session_state.last_question
        and st.session_state.last_session_id == st.session_state.active_session_id
    ):
        st.session_state.question_input = st.session_state.last_question


# ── Markdown → HTML ───────────────────────────────────────────────────────────

def _md_to_html(text: str) -> str:
    """Minimal markdown → HTML for LLM answer text (no external dep)."""
    # Escape HTML entities first
    t = html.escape(text)
    # Headings (most-specific first to avoid ## matching inside ###)
    t = re.sub(r"^### (.+)$", r"<h3>\1</h3>", t, flags=re.MULTILINE)
    t = re.sub(r"^## (.+)$", r"<h2>\1</h2>", t, flags=re.MULTILINE)
    t = re.sub(r"^# (.+)$", r"<h1>\1</h1>", t, flags=re.MULTILINE)
    # Fenced code blocks
    t = re.sub(
        r"```[^\n]*\n(.*?)```",
        lambda m: f"<pre><code>{m.group(1)}</code></pre>",
        t,
        flags=re.DOTALL,
    )
    # Inline code
    t = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", t)
    # Bold
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    # Italic
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
    # Bullet lists — collect runs of "- item" lines
    def _list_block(m: re.Match) -> str:
        items = re.findall(r"^[-•]\s+(.+)$", m.group(0), re.MULTILINE)
        lis = "".join(f"<li>{i}</li>" for i in items)
        return f"<ul>{lis}</ul>"
    t = re.sub(r"(?:^[-•] .+\n?)+", _list_block, t, flags=re.MULTILINE)
    # Paragraphs: split on blank lines
    paras = re.split(r"\n{2,}", t.strip())
    parts: list[str] = []
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if p.startswith(("<ul>", "<pre>", "<h1>", "<h2>", "<h3>")):
            parts.append(p)
        else:
            parts.append(f"<p>{p.replace(chr(10), ' ')}</p>")
    return "\n".join(parts)


# ── Score helpers ─────────────────────────────────────────────────────────────

def _score_color(score: float) -> str:
    if score >= 0.55:
        return "#10b981"   # emerald
    if score >= 0.40:
        return "#f59e0b"   # amber
    return "#ef4444"       # red


# ── Component renderers ───────────────────────────────────────────────────────

def _render_hero(collection: str | None = None) -> None:
    if collection == cfg.user_collection_name:
        tagline = "Semantic search &amp; grounded answers over your uploaded regulatory documents"
    else:
        tagline = "Semantic search &amp; grounded answers over regulatory and policy documents"
    st.markdown(
        f"""
        <div class="rag-hero">
          <div class="rag-wordmark">InsightPDF</div>
          <div class="rag-tagline">{tagline}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_answer_card(rag_result: RagAnswer) -> None:
    answer_html = _md_to_html(rag_result.answer)

    retrieval_only_html = ""
    if rag_result.metadata.get("retrieval_only"):
        retrieval_only_html = (
            '<div class="retrieval-only-banner">'
            "Retrieval-only mode — add an API key to <code>.env</code> to enable generated answers."
            "</div>"
        )

    st.markdown(
        f"""
        {retrieval_only_html}
        <div class="answer-card">
          <div class="answer-eyebrow">
            <span class="answer-label-text">Answer</span>
          </div>
          <div class="answer-body">{answer_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── PDF viewer ────────────────────────────────────────────────────────────────

def _resolve_pdf_path(source: str) -> Path | None:
    """Return the on-disk path for a source filename, or None if not found."""
    for candidate in (
        _DATA_DIR / source,                   # course material
        _DATA_DIR / "uploads" / source,       # user uploads
    ):
        if candidate.exists():
            return candidate
    return None


def _highlight_passage(page_text: str, chunk_text: str) -> str:
    """Return HTML of page_text with the first occurrence of the chunk
    wrapped in a highlight span.  Falls back to plain escaped text."""
    # Use first 120 chars as search anchor — reliable across whitespace variations
    key = chunk_text[:120].strip()
    idx = page_text.lower().find(key.lower())
    if idx < 0:
        return html.escape(page_text)
    end = idx + len(chunk_text)
    return (
        html.escape(page_text[:idx])
        + '<mark style="background:rgba(99,102,241,0.35);color:#c7d2fe;'
          'border-radius:3px;padding:0 2px">'
        + html.escape(page_text[idx:end])
        + "</mark>"
        + html.escape(page_text[end:])
    )


@st.dialog("📄 Source document", width="large")
def _show_pdf_dialog(pdf_path: Path, page: int, chunk_text: str) -> None:
    """Text-based page viewer: extracted page text with retrieved chunk highlighted."""
    import pypdf

    st.caption(f"**{pdf_path.name}** — page {page}")

    # ── Extract page text ──────────────────────────────────────────────────
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
        if page < 1 or page > n_pages:
            st.error(f"Page {page} out of range (document has {n_pages} pages).")
            return
        page_text = reader.pages[page - 1].extract_text() or ""
    except Exception as exc:
        st.error(f"Cannot read PDF: {exc}")
        return

    # ── Retrieved passage callout ──────────────────────────────────────────
    st.markdown(
        f"""
        <div style="background:rgba(99,102,241,0.10);border:1px solid rgba(99,102,241,0.30);
                    border-left:4px solid #6366f1;border-radius:8px;
                    padding:0.9rem 1.2rem;margin-bottom:1rem">
          <div style="font-size:0.62rem;font-weight:700;letter-spacing:0.12em;
                      text-transform:uppercase;color:#818cf8;margin-bottom:0.45rem">
            Retrieved passage
          </div>
          <div style="font-size:0.85rem;color:#c7d2fe;line-height:1.75;
                      white-space:pre-wrap;word-wrap:break-word">
            {html.escape(chunk_text)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Full page text with highlight ─────────────────────────────────────
    if page_text:
        highlighted = _highlight_passage(page_text, chunk_text)
        st.markdown(
            f"""
            <div style="background:#0d0d1c;border:1px solid #1e1e38;border-radius:10px;
                        padding:1.2rem 1.5rem;font-size:0.84rem;color:#a8b8cc;
                        line-height:1.8;white-space:pre-wrap;word-wrap:break-word;
                        max-height:58vh;overflow-y:auto">
              <div style="font-size:0.62rem;font-weight:700;letter-spacing:0.12em;
                          text-transform:uppercase;color:#3d4f68;margin-bottom:0.6rem">
                Full page {page}
              </div>
              {highlighted}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No text could be extracted from this page (image-only PDF?).")


# ── Chunk card ────────────────────────────────────────────────────────────────

def _render_chunk_card(rank: int, result: SearchResult) -> None:
    color = _score_color(result.score)
    fill_pct = int(result.score * 100)
    fname = result.source
    display_name = fname if len(fname) <= 30 else "…" + fname[-27:]

    # Card with full (un-truncated) chunk text
    st.markdown(
        f"""
        <div class="chunk-card">
          <div class="chunk-header">
            <div class="chunk-left">
              <span class="chunk-rank">#{rank:02d}</span>
              <span class="chunk-file" title="{html.escape(fname)}">{html.escape(display_name)}</span>
              <span class="chunk-page">p.{result.page}</span>
            </div>
            <div class="chunk-score">
              <div class="chunk-score-bar">
                <div class="chunk-score-fill"
                     style="width:{fill_pct}%;background:{color}"></div>
              </div>
              <span class="chunk-score-val" style="color:{color}">{result.score:.3f}</span>
            </div>
          </div>
          <div class="chunk-text-full">{html.escape(result.text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # "Open in PDF" button — only shown when the source file is on disk
    pdf_path = _resolve_pdf_path(result.source)
    if pdf_path:
        col, _ = st.columns([2, 5])
        with col:
            if st.button(
                f"📄  Open in PDF — p. {result.page}",
                key=f"view_pdf_{rank}_{result.source}",
                type="secondary",
                use_container_width=True,
            ):
                _show_pdf_dialog(pdf_path, result.page, result.text)
    # breathing room between cards
    st.markdown('<div style="margin-bottom:0.3rem"></div>', unsafe_allow_html=True)


def _render_chunks_section(contexts: list[SearchResult]) -> None:
    st.markdown(
        f"""
        <div class="chunks-header">
          <span class="chunks-title">Retrieved chunks</span>
          <span class="chunks-count">{len(contexts)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for rank, chunk in enumerate(contexts, 1):
        _render_chunk_card(rank, chunk)


def _history_label(entry: dict) -> str:
    question = entry["question"].strip()
    return question if len(question) <= 48 else question[:45] + "..."


def _render_history_rail(current_collection: str) -> None:
    current_session_id = st.session_state.get("active_session_id")
    history = [
        entry for entry in st.session_state.history
        if entry.get("collection") == current_collection
        and entry.get("session_id") == current_session_id
    ]

    st.markdown(
        f"""
        <div class="history-rail">
          <div class="history-rail-header">
            <span class="history-rail-title">Question history</span>
            <span class="history-rail-count">{len(history)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not history:
        st.markdown(
            '<div class="history-empty">Noch keine Fragen in diesem Datenraum. '
            'Neue Antworten erscheinen hier und bleiben auch nach Refresh erhalten.</div>',
            unsafe_allow_html=True,
        )
        return

    search = st.text_input(
        "History search",
        value=st.session_state.get("history_search", ""),
        placeholder="Search questions...",
        key="history_search",
        label_visibility="collapsed",
    ).strip().lower()

    top_controls_left, top_controls_right = st.columns([2.3, 1], gap="small")
    with top_controls_left:
        st.caption("Grouped by date. Filter matches question text.")
    with top_controls_right:
        if st.button("Clear all", key=f"clear_history_{current_collection}", use_container_width=True):
            _delete_history_for_collection(current_collection)
            st.rerun()

    filtered_history = [
        entry for entry in history
        if not search or search in entry.get("question", "").lower()
    ]

    if not filtered_history:
        st.markdown(
            '<div class="history-empty">No results for the current search term.</div>',
            unsafe_allow_html=True,
        )
        return

    current_date = None
    for entry in filtered_history:
        date_label = _history_date_label(entry)
        if date_label != current_date:
            current_date = date_label
            st.markdown(
                f'<div class="history-date-group">{html.escape(date_label)}</div>',
                unsafe_allow_html=True,
            )

        is_active = st.session_state.active_history_id == entry["id"]
        timestamp = entry.get("created_at", "").replace("T", " ")
        st.markdown(
            f'<div class="history-meta">{html.escape(timestamp)}</div>',
            unsafe_allow_html=True,
        )

        select_col, delete_col = st.columns([5, 1], gap="small")
        with select_col:
            if st.button(
                _history_label(entry),
                key=f"history_{entry['id']}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                _activate_history_entry(entry)
                st.rerun()
        with delete_col:
            if st.button(
                "✕",
                key=f"delete_history_{entry['id']}",
                use_container_width=True,
                type="secondary",
            ):
                _delete_history_entry(entry["id"])
                st.rerun()


# ── Upload sidebar widget ─────────────────────────────────────────────────────

def _render_documents_panel(
    collection_name: str,
    session_id: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> bool:
    """Unified document management panel combining upload and indexed documents display.

    Shows upload widget, ingest results, and indexed documents for the active session.
    Returns True if documents are indexed for this session.
    """
    st.markdown(
        '<div style="font-size:0.9rem;font-weight:700;letter-spacing:0.14em;'
        'text-transform:uppercase;color:#a78bfa;margin-bottom:0.5rem">'
        "Uploaded PDFs</div>",
        unsafe_allow_html=True,
    )

    # ── Load corpus (session-filtered) ─────────────────────────────────────
    try:
        indexed_sources, info = _load_corpus(collection_name, session_id=session_id)
    except Exception:
        st.markdown(
            '<div class="corpus-error">Cannot reach Qdrant — run docker compose up -d</div>',
            unsafe_allow_html=True,
        )
        indexed_sources = []
        info = {}

    indexed_names = {src.name for src in indexed_sources}
    total_chunks = info.get("total_points", 0)
    doc_count = len(indexed_sources)

    # ── Ingest results from just-completed upload ──────────────────────────
    if "just_ingested" in st.session_state:
        for fname, result in st.session_state.pop("just_ingested").items():
            short = fname if len(fname) <= 28 else fname[:25] + "…"
            if "error" in result:
                st.error(f"✗ {short}: {result['error']}")
            elif result.get("chunks", 0) == 0:
                st.warning(f"⚠ {short}: no text found — image-only PDF?")
            else:
                st.success(f"✓ {short} · {result['chunks']} chunks")

    # ── File uploader ─────────────────────────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploaded_pdfs_{session_id or 'default'}",
        label_visibility="collapsed",
    )

    if uploaded_files:
        new_files = [f for f in uploaded_files if f.name not in indexed_names]
        already_files = [f for f in uploaded_files if f.name in indexed_names]
        targets = new_files if new_files else already_files

        if already_files and not new_files:
            names = ", ".join(f.name for f in already_files[:2])
            if len(already_files) > 2:
                names += f" +{len(already_files) - 2}"
            st.caption(f"ℹ Already indexed — re-upload overwrites: {names}")

        if targets:
            st.info(f"📌 Indexing to current session (session_id={session_id})")
            go = st.button("Embed & index →", type="primary", use_container_width=True)

            if go:
                ingest_results: dict[str, dict] = {}
                for f in targets:
                    with st.spinner(f"Processing {f.name}…"):
                        try:
                            summary = ingest_upload(
                                f.read(),
                                f.name,
                                collection_name,
                                session_id=session_id,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                            )
                            ingest_results[f.name] = summary
                        except Exception as exc:
                            ingest_results[f.name] = {"error": str(exc)}
                st.session_state.just_ingested = ingest_results
                _save_preferences(active_session_id=session_id)
                _load_corpus.clear()
                st.rerun()

    # ── Indexed documents list ─────────────────────────────────────────────
    if indexed_sources:
        st.markdown(
            f"""
            <div class="corpus-header" style="margin-top:1rem;">
              <span class="corpus-total">{doc_count} doc{"s" if doc_count != 1 else ""} · {total_chunks} chunks</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for src in indexed_sources:
            display = src.name.removesuffix(".pdf")
            display = display if len(display) <= 32 else display[:29] + "…"
            page_label = (
                f"pp. {src.page_min}–{src.page_max}"
                if src.page_min != src.page_max
                else f"p. {src.page_min}"
            )

            col_info, col_delete = st.columns([1, 0.2])

            with col_info:
                st.markdown(
                    f"""
                    <div class="source-card">
                      <span class="source-name" title="{html.escape(src.name)}">{html.escape(display)}</span>
                      <div class="source-badges">
                        <span class="source-badge-accent">{src.chunks} chunks</span>
                        <span class="source-badge">{page_label}</span>
                      </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            with col_delete:
                if st.button("🗑️", key=f"delete_{src.name}", help="Delete this document", use_container_width=True):
                    try:
                        from app.upload import delete_source
                        delete_source(src.name, collection_name=collection_name, session_id=session_id)
                        st.success(f"Deleted '{src.name}'")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {e}")

    return bool(indexed_sources)


@st.cache_data(ttl=60, show_spinner=False)
def _load_corpus(collection_name: str, session_id: str | None = None) -> tuple[list[SourceInfo], dict]:
    """Fetches source list and collection info from Qdrant (cached 60 s per collection)."""
    sources = list_sources(collection_name, session_id=session_id)
    info = get_collection_info(collection_name, session_id=session_id)
    return sources, info


# ── Session Dialog ────────────────────────────────────────────────────────────

@st.dialog("Create Session")
def _show_create_session_dialog(sessions_list):
    """Modal dialog for creating a new session."""
    from app.sessions import SessionManager
    from pathlib import Path

    sessions_file = Path(".ragops_ui") / "sessions.json"
    sm = SessionManager(sessions_file)

    session_name = st.text_input("Session name", placeholder="e.g., Project X Docs")
    col_ok, col_cancel = st.columns(2)

    with col_ok:
        if st.button("Create", use_container_width=True):
            if not session_name or not session_name.strip():
                st.error("Session name cannot be empty")
            elif any(s.name == session_name for s in sessions_list):
                st.error(f"Session '{session_name}' already exists")
            else:
                try:
                    with st.spinner("Starting Qdrant container…"):
                        new_session = sm.create_session(session_name)
                    st.session_state.active_session_id = new_session.session_id
                    st.session_state.session_selector = new_session.name
                    cfg.set_active_session(new_session.session_id)
                    _clear_active_answer()
                    st.session_state.history_search = ""
                    _save_preferences(active_session_id=new_session.session_id)
                    _load_corpus.clear()  # Clear cache so new empty session doesn't show old docs
                    st.success(f"✓ Session '{session_name}' created!")
                    st.rerun()
                except Exception as e:
                    error_msg = str(e)
                    st.error(f"❌ Failed to create session: {error_msg}")

                    # Try to show recent log entries for debugging
                    log_file = Path(".ragops_ui") / "session_creation.log"
                    if log_file.exists():
                        try:
                            with open(log_file) as f:
                                lines = f.readlines()[-10:]  # Last 10 lines
                            if lines:
                                with st.expander("📋 Debug logs"):
                                    st.code("".join(lines), language="log")
                        except Exception:
                            pass

    with col_cancel:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


@st.dialog("Manage Session")
def _show_rename_session_dialog(current_session, sessions_list):
    """Modal dialog for renaming or deleting the active session."""
    from app.sessions import SessionManager
    from pathlib import Path

    sessions_file = Path(".ragops_ui") / "sessions.json"
    sm = SessionManager(sessions_file)

    session_name = st.text_input(
        "Session name",
        value=current_session.name,
        placeholder="e.g., Project X Docs",
    )
    col_ok, col_cancel = st.columns(2)

    with col_ok:
        if st.button("Save", use_container_width=True):
            cleaned_name = session_name.strip()
            if not cleaned_name:
                st.error("Session name cannot be empty")
            elif any(
                s.name == cleaned_name and s.session_id != current_session.session_id
                for s in sessions_list
            ):
                st.error(f"Session '{cleaned_name}' already exists")
            else:
                try:
                    renamed_session = sm.rename_session(
                        current_session.session_id,
                        cleaned_name,
                    )
                    st.session_state.session_selector = renamed_session.name
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to rename session: {e}")

    with col_cancel:
        if st.button("Cancel", use_container_width=True):
            st.rerun()

    if current_session.session_id != "default":
        st.divider()
        st.caption("Delete this session, its uploaded documents, and its local chat history.")
        confirm_delete = st.checkbox(
            "I understand this permanently deletes the current session.",
            key=f"confirm_delete_session_{current_session.session_id}",
        )
        if st.button(
            "Delete session",
            type="secondary",
            use_container_width=True,
            disabled=not confirm_delete,
        ):
            try:
                sm.delete_session(current_session.session_id)
                _delete_history_for_session(current_session.session_id)
                st.session_state.active_session_id = "default"
                cfg.set_active_session("default")
                st.session_state.session_selector = "My Documents"
                _save_preferences(active_session_id="default")
                _load_corpus.clear()
                st.rerun()
            except Exception as e:
                st.error(f"Failed to delete session: {e}")


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar() -> tuple[int, float, int, int, bool, str, bool]:
    with st.sidebar:
        # ── Session tabs ──────────────────────────────────────────
        from app.sessions import SessionManager
        from pathlib import Path

        sessions_file = Path(".ragops_ui") / "sessions.json"
        sm = SessionManager(sessions_file)
        sessions = sm.list_sessions()

        col1, col2, col3 = st.columns([0.70, 0.15, 0.15])
        with col1:
            session_names = [s.name for s in sessions]
            current_idx = next(
                (i for i, s in enumerate(sessions) if s.session_id == st.session_state.active_session_id),
                0,
            )
            selected_name = st.selectbox(
                "Session",
                session_names,
                index=current_idx,
                key="session_selector",
                filter_mode=None,
                label_visibility="collapsed",
            )
            selected_session = next(s for s in sessions if s.name == selected_name)
            if selected_session.session_id != st.session_state.active_session_id:
                st.session_state.active_session_id = selected_session.session_id
                cfg.set_active_session(selected_session.session_id)
                _clear_active_answer()
                st.session_state.history_search = ""
                _load_corpus.clear()
                _save_preferences(active_session_id=selected_session.session_id)
                st.rerun()

        with col2:
            if st.button("✎", help="Rename or delete current session", use_container_width=True):
                _show_rename_session_dialog(selected_session, sessions)

        with col3:
            if st.button("➕", help="Create new session", use_container_width=True):
                _show_create_session_dialog(sessions)

        st.divider()

        # ── Unified document management panel ──────────────────────────────
        collection = cfg.user_collection_name
        chunk_size = st.slider(
            "Chunk size",
            min_value=200,
            max_value=2000,
            step=50,
            key="chunk_size_user",
            help="Character budget per chunk during indexing.",
        )
        max_overlap = max(0, chunk_size - 1)
        if st.session_state.chunk_overlap_user > max_overlap:
            st.session_state.chunk_overlap_user = max_overlap
        chunk_overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=max_overlap,
            step=25,
            key="chunk_overlap_user",
            help="Characters repeated into the next chunk to reduce boundary loss.",
        )
        st.caption("Chunking settings apply to newly uploaded or re-indexed documents in this session.")

        has_docs = _render_documents_panel(
            collection,
            session_id=st.session_state.active_session_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        st.divider()

        # ── Search settings ───────────────────────────────────────
        st.title("Settings")

        top_k = st.slider(
            "Top-K results",
            min_value=1,
            max_value=cfg.max_top_k,
            value=cfg.default_top_k,
        )
        score_threshold = st.slider(
            "Score threshold",
            min_value=0.0,
            max_value=1.0,
            key="score_threshold_user",
            step=0.05,
            help="Min cosine similarity for uploads. User PDFs are more heterogeneous, so the default is intentionally relaxed.",
        )
        st.caption("User documents often contain heterogeneous formatting and OCR noise, so the default threshold stays intentionally conservative.")
        show_chunks = st.checkbox("Show retrieved chunks", value=True)

        st.divider()
        if st.button("Re-index session", use_container_width=True):
            with st.spinner("Rebuilding index…"):
                try:
                    from app.ingest import run_ingest
                    run_ingest(
                        rebuild=True,
                        session_id=st.session_state.active_session_id,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    _load_corpus.clear()
                    st.success("Index rebuilt.")
                except Exception as exc:
                    st.error(f"Failed: {exc}")

        st.divider()
        provider = cfg.llm_provider.upper()
        key_name = f"{provider}_API_KEY"
        if is_api_key_available():
            st.success(f"{key_name} ✓")
        else:
            st.warning(
                f"**{key_name}** not set.\n\n"
                "Add it to `.env` — retrieval-only mode active."
            )

        st.divider()
        st.caption(
            f"Session: `{selected_session.name}`  \n"
            f"Embedding: `{cfg.embedding_model.split('/')[-1]}`  \n"
            f"LLM: `{cfg.llm_model}`"
        )
        _save_preferences(
            active_session_id=st.session_state.active_session_id,
            active_history_id=st.session_state.active_history_id,
            score_threshold_course=st.session_state.score_threshold_course,
            score_threshold_user=st.session_state.score_threshold_user,
            chunk_size_user=st.session_state.chunk_size_user,
            chunk_overlap_user=st.session_state.chunk_overlap_user,
        )

    return top_k, score_threshold, chunk_size, chunk_overlap, show_chunks, collection, has_docs


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="InsightPDF",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()

    # Inject design system
    st.markdown(_CSS, unsafe_allow_html=True)

    top_k, score_threshold, chunk_size, chunk_overlap, show_chunks, collection, has_docs = _render_sidebar()
    _sync_question_input()

    col_main, col_history = st.columns([4.8, 1.6], gap="large")

    with col_main:
        _render_hero(collection)

        if collection == cfg.user_collection_name and not has_docs:
            st.markdown(
                '<div class="upload-empty">'
                '<div class="upload-empty-text">'
                "Upload and index at least one PDF using the sidebar panel ← "
                "to start asking questions."
                "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            col_input, col_btn = st.columns([5, 1])
            with col_input:
                question = st.text_input(
                    "question",
                    placeholder="e.g. What does Article 22 require for automated decisions?",
                    label_visibility="collapsed",
                    key="question_input",
                )
            with col_btn:
                ask_clicked = st.button("Ask →", type="primary", use_container_width=True)

            stored_result = st.session_state.get("last_rag_result")
            stored_collection = st.session_state.get("last_collection")
            has_stored_result = (
                stored_result is not None
                and stored_collection == collection
            )
            if ask_clicked and not question.strip():
                st.warning("Enter a question above.")
            else:
                rag_result = None
                has_stored_result = (
                    st.session_state.last_rag_result is not None
                    and st.session_state.last_collection == collection
                    and st.session_state.last_session_id == st.session_state.active_session_id
                    and question.strip() == st.session_state.last_question
                )
                stored_result = st.session_state.last_rag_result

                if ask_clicked:
                    with st.spinner("Searching…"):
                        try:
                            rag_result = answer_question(
                                question.strip(),
                                top_k=top_k,
                                score_threshold=score_threshold,
                                collection_name=collection,
                                session_id=st.session_state.active_session_id,
                            )
                        except ConnectionRefusedError:
                            st.error("**Qdrant unreachable.** Run `docker compose up -d`.")
                        except Exception as exc:
                            msg = str(exc)
                            if "connect" in msg.lower():
                                st.error(
                                    f"**Cannot reach Qdrant at `{cfg.qdrant_url}`.**  "
                                    "Run `docker compose up -d`."
                                )
                            else:
                                st.error(f"Unexpected error: {exc}")

                    if rag_result is not None:
                        rag_result.metadata.update(
                            {
                                "chunk_size": chunk_size,
                                "chunk_overlap": chunk_overlap,
                                "session_id": st.session_state.active_session_id,
                                "collection": collection,
                            }
                        )
                        _append_history_entry(question.strip(), collection, rag_result)
                        _log_query(question.strip(), rag_result, collection)
                elif has_stored_result:
                    rag_result = stored_result

                # Debug: Show if we're using a stored result from history
                if has_stored_result and rag_result is not None:
                    st.caption(f"📌 Loaded from history: {question[:50]}...")

                if rag_result is None:
                    st.markdown(
                        '<div class="idle-hint">'
                        "Enter a question and press <strong>Ask</strong> to search the corpus."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                elif not rag_result.contexts:
                    st.markdown(
                        '<div class="empty-state">'
                        '<div class="empty-state-text">'
                        "No results found above the score threshold. "
                        "Lower the threshold in the sidebar or rephrase your query."
                        "</div></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    _render_answer_card(rag_result)

                    with st.expander("Run metadata", expanded=False):
                        st.json(rag_result.metadata)

                    if show_chunks:
                        _render_chunks_section(rag_result.contexts)

    with col_history:
        _render_history_rail(collection)


if __name__ == "__main__":
    main()
