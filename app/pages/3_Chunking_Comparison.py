"""
Chunking Strategy Comparison page.

Displays results from eval/chunking_comparison.json (produced by
`python -m app.chunking_eval`).  Shows a side-by-side RAGAS metrics table,
chunk count comparison, and per-strategy explanations of the observed quality.

Run as part of the Streamlit multi-page app:
    streamlit run app/ui.py

To populate the data:
    python -m app.chunking_eval              # full run (re-index + RAGAS)
    python -m app.chunking_eval --dry-run    # retrieval only, no LLM cost
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import streamlit as st
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_RESULTS_FILE = _PROJECT_ROOT / "eval" / "chunking_comparison.json"
_CHUNK_SIZE_FILE = _PROJECT_ROOT / "eval" / "chunk_size_comparison.json"

# ── CSS ───────────────────────────────────────────────────────────────────────

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: #07070f !important;
}
[data-testid="stMain"] { background: #07070f !important; }
.main .block-container { padding: 2.5rem 3rem 4rem !important; max-width: 1100px !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; height: 0 !important; }
[data-testid="stAppViewContainer"] { margin-top: 0 !important; }
[data-testid="stSidebar"] {
    transform: none !important; min-width: 21rem !important; width: 21rem !important;
    visibility: visible !important; display: block !important;
    background: #0b0b16 !important; border-right: 1px solid rgba(99,102,241,0.35) !important;
}
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] { display: none !important; }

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

.section-title {
    font-size: 0.92rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: #8a98b0; margin: 1.75rem 0 0.75rem;
}
.strategy-card {
    background: #0d0d1c; border: 1px solid #1a1a2e; border-radius: 14px;
    padding: 1.25rem 1.5rem; margin-bottom: 0.75rem;
}
.strategy-name { font-size: 1.1rem; font-weight: 600; color: #e2e8f0; margin-bottom: 0.5rem; }
.strategy-desc { font-size: 0.98rem; color: #8a98b0; line-height: 1.65; }
.badge {
    display: inline-block; border-radius: 6px; padding: 0.15rem 0.6rem;
    font-size: 0.86rem; font-weight: 600; margin-right: 0.4rem; margin-bottom: 0.3rem;
}
.badge-good { background: rgba(16,185,129,0.12); color: #34d399; border: 1px solid rgba(16,185,129,0.2); }
.badge-mid  { background: rgba(245,158,11,0.10); color: #fbbf24; border: 1px solid rgba(245,158,11,0.2); }
.badge-bad  { background: rgba(239,68,68,0.10);  color: #f87171; border: 1px solid rgba(239,68,68,0.2); }
.constant-box {
    background: rgba(99,102,241,0.06); border: 1px solid rgba(99,102,241,0.18);
    border-radius: 10px; padding: 0.75rem 1rem; font-size: 0.94rem;
    color: #818cf8; margin-bottom: 1.25rem; line-height: 1.8;
}
[data-testid="stAlert"] { border-radius: 12px !important; font-size: 0.92rem !important; }
</style>
"""

st.set_page_config(page_title="InsightPDF · Chunking Comparison", page_icon="📐", layout="wide")
st.markdown(_CSS, unsafe_allow_html=True)


# ── Load results ──────────────────────────────────────────────────────────────

def _load() -> dict | None:
    if not _RESULTS_FILE.exists():
        return None
    try:
        with open(_RESULTS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return None


data = _load()

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="padding:2rem 0 2rem;border-bottom:1px solid #111120;margin-bottom:2rem">
      <div style="font-size:1.5rem;font-weight:600;letter-spacing:-0.02em;
                  background:linear-gradient(120deg,#e2e8f0,#c7d2fe 55%,#a5b4fc);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  background-clip:text;line-height:1;margin-bottom:0.5rem">
        Chunking Strategy Comparison
      </div>
      <div style="color:#8a98b0;font-size:0.95rem">
        RAGAS metrics across three chunking strategies — one variable changed at a time
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if data is None:
    st.warning(
        "No comparison results found. Run the evaluation first:\n\n"
        "```bash\n"
        "# Quick (retrieval only, no LLM cost):\n"
        "python -m app.chunking_eval --dry-run\n\n"
        "# Full (RAGAS scoring):\n"
        "python -m app.chunking_eval\n"
        "```"
    )
    st.stop()

strategies = data.get("strategies", [])
config = data.get("config", {})
timestamp = data.get("timestamp", "")

# ── Load chunk-size sweep data (merged into the same view) ───────────────────

def _load_chunk_size_data() -> dict | None:
    if not _CHUNK_SIZE_FILE.exists():
        return None
    try:
        with open(_CHUNK_SIZE_FILE) as fh:
            return json.load(fh)
    except Exception:
        return None

cs_data = _load_chunk_size_data()

# ── What was held constant ────────────────────────────────────────────────────

st.markdown(
    f'<div class="constant-box">'
    f"<strong style='color:#c7d2fe'>Controlled variables (held constant across all strategies):</strong><br>"
    f"embedding = {config.get('embedding_model', chr(8212)).split('/')[-1]}  &middot;  "
    f"LLM = {config.get('llm_model', chr(8212))}  &middot;  "
    f"top_k = {config.get('top_k', chr(8212))}  &middot;  "
    f"threshold = {config.get('score_threshold', chr(8212))}"
    f"</div>",
    unsafe_allow_html=True,
)

# ── Unified metrics table ────────────────────────────────────────────────────
# Merges strategy comparison rows AND chunk-size sweep rows into one table.

st.markdown('<div class="section-title">RAGAS Metrics Summary</div>', unsafe_allow_html=True)
st.caption(
    "All metrics are 0–1 (higher is better). "
    "Green ≥ 0.7 · Yellow ≥ 0.4 · Red < 0.4."
)


def _make_row(label: str, chunk_size, overlap, entry: dict) -> dict:
    rag = entry.get("ragas", {})
    return {
        "Config": label,
        "Chunk Size": chunk_size,
        "Overlap": overlap,
        "Chunks": entry.get("chunk_count", chr(8212)),
        "Avg Score": f"{entry['avg_top_score']:.3f}" if entry.get("avg_top_score") is not None else "N/A",
        "Avg ms": f"{entry['avg_latency_ms']:.0f}" if entry.get("avg_latency_ms") is not None else "N/A",
        "Faithfulness": rag.get("faithfulness"),
        "Ans. Relevancy": rag.get("answer_relevancy"),
        "Ctx. Recall": rag.get("context_recall"),
        "Ctx. Precision": rag.get("context_precision"),
    }


rows = []

# Strategy comparison rows (chunk_size held constant)
default_cs = config.get("chunk_size", 800)
default_ovlp = config.get("chunk_overlap", 150)
for s in strategies:
    rows.append(_make_row(
        label=f"{s['strategy']}",
        chunk_size=default_cs,
        overlap=default_ovlp,
        entry=s,
    ))

# Chunk-size sweep rows (strategy held constant, chunk_size varies)
if cs_data:
    cs_strategy = cs_data.get("strategy", "paragraph")
    for entry in cs_data.get("chunk_sizes", []):
        cs = entry.get("chunk_size", 0)
        # Skip the default chunk_size — it's already in the strategy rows
        if cs == default_cs:
            continue
        rows.append(_make_row(
            label=f"{cs_strategy} (cs={cs})",
            chunk_size=cs,
            overlap=entry.get("chunk_overlap", chr(8212)),
            entry=entry,
        ))

df = pd.DataFrame(rows)

# Sort by chunk size so rows are ordered small → large
df = df.sort_values("Chunk Size", ascending=True).reset_index(drop=True)

metric_cols = ["Faithfulness", "Ans. Relevancy", "Ctx. Recall", "Ctx. Precision"]
display_df = df.copy()
for col in metric_cols:
    display_df[col] = display_df[col].apply(
        lambda v: f"{v:.2f}" if isinstance(v, float) and not math.isnan(v) else "N/A"
    )

st.dataframe(display_df.set_index("Config"), use_container_width=True)

# ── Bar charts ────────────────────────────────────────────────────────────────

all_entries_for_charts = []

# Strategy entries
for s in strategies:
    rag = s.get("ragas", {})
    all_entries_for_charts.append({
        "label": s["strategy"],
        "chunks": s.get("chunk_count", 0),
        "faithfulness": rag.get("faithfulness") or 0.0,
        "answer_relevancy": rag.get("answer_relevancy") or 0.0,
        "context_recall": rag.get("context_recall") or 0.0,
        "context_precision": rag.get("context_precision") or 0.0,
    })

# Chunk-size sweep entries
if cs_data:
    cs_strategy = cs_data.get("strategy", "paragraph")
    for entry in cs_data.get("chunk_sizes", []):
        cs = entry.get("chunk_size", 0)
        if cs == default_cs:
            continue
        rag = entry.get("ragas", {})
        all_entries_for_charts.append({
            "label": f"{cs_strategy} (cs={cs})",
            "chunks": entry.get("chunk_count", 0),
            "faithfulness": rag.get("faithfulness") or 0.0,
            "answer_relevancy": rag.get("answer_relevancy") or 0.0,
            "context_recall": rag.get("context_recall") or 0.0,
            "context_precision": rag.get("context_precision") or 0.0,
        })

has_ragas = any(e["faithfulness"] > 0 or e["answer_relevancy"] > 0 for e in all_entries_for_charts)
if has_ragas:
    st.markdown('<div class="section-title">Visual Comparison</div>', unsafe_allow_html=True)
    chart_df = pd.DataFrame(all_entries_for_charts).set_index("label")
    chart_df = chart_df.drop(columns=["chunks"])
    st.bar_chart(chart_df, height=280)

# ── Chunk count comparison ────────────────────────────────────────────────────

st.markdown('<div class="section-title">Chunk Count Comparison</div>', unsafe_allow_html=True)
st.caption(
    "Shows how strategy and chunk size both affect the number of indexed chunks. "
    "More chunks ≠ better retrieval."
)
chunk_data = pd.DataFrame(
    [{"config": e["label"], "chunks": e["chunks"]} for e in all_entries_for_charts]
).set_index("config")
st.bar_chart(chunk_data, height=220)

# ── Per-strategy explanations ─────────────────────────────────────────────────

st.markdown('<div class="section-title">Why Results Differ</div>', unsafe_allow_html=True)

for s in strategies:
    strat = s["strategy"]
    rag = s.get("ragas", {})
    faith = rag.get("faithfulness")
    rel = rag.get("answer_relevancy")

    # Pick quality badge
    score_val = (faith or 0) + (rel or 0)
    if score_val >= 1.3:
        badge = '<span class="badge badge-good">Best</span>'
    elif score_val >= 0.8:
        badge = '<span class="badge badge-mid">Medium</span>'
    else:
        badge = '<span class="badge badge-bad">Worst</span>'

    st.markdown(
        f'<div class="strategy-card">'
        f'<div class="strategy-name">{strat} {badge}</div>'
        f'<div class="strategy-desc">{s["description"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ── Per-question details ───────────────────────────────────────────────────────

with st.expander("Per-question detail (all strategies)", expanded=False):
    for s in strategies:
        pq = s.get("per_question", [])
        if not pq:
            continue
        st.markdown(f"**{s['strategy']}**")
        pq_rows = []
        for r in pq:
            pq_rows.append({
                "Question": r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
                "Score": f"{r.get('top_score', 0):.3f}",
                "Faithfulness": f"{r['faithfulness']:.2f}" if isinstance(r.get("faithfulness"), float) else "N/A",
                "Ans. Rel.": f"{r['answer_relevancy']:.2f}" if isinstance(r.get("answer_relevancy"), float) else "N/A",
            })
        st.dataframe(pd.DataFrame(pq_rows), use_container_width=True, hide_index=True)
        st.markdown("")

# ── Per-question details (all configs) ────────────────────────────────────────

with st.expander("Per-question detail (all strategies)", expanded=False):
    for s in strategies:
        pq = s.get("per_question", [])
        if not pq:
            continue
        st.markdown(f"**{s['strategy']}  (chunk_size={default_cs})**")
        pq_rows = []
        for r in pq:
            pq_rows.append({
                "Question": r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
                "Score": f"{r.get('top_score', 0):.3f}",
                "Faithfulness": f"{r['faithfulness']:.2f}" if isinstance(r.get("faithfulness"), float) else "N/A",
                "Ans. Rel.": f"{r['answer_relevancy']:.2f}" if isinstance(r.get("answer_relevancy"), float) else "N/A",
            })
        st.dataframe(pd.DataFrame(pq_rows), use_container_width=True, hide_index=True)
        st.markdown("")

    # Chunk-size sweep per-question details
    if cs_data:
        for entry in cs_data.get("chunk_sizes", []):
            cs = entry.get("chunk_size", 0)
            if cs == default_cs:
                continue
            pq = entry.get("per_question", [])
            if not pq:
                continue
            st.markdown(f"**{cs_data.get('strategy', 'paragraph')}  (chunk_size={cs})**")
            pq_rows = []
            for r in pq:
                pq_rows.append({
                    "Question": r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
                    "Hit": "✅" if r.get("retrieval_hit") else ("❌" if r.get("retrieval_hit") is False else "—"),
                    "Score": f"{r.get('top_score', 0):.3f}",
                    "Faithfulness": f"{r['faithfulness']:.2f}" if isinstance(r.get("faithfulness"), float) else "N/A",
                    "Ans. Rel.": f"{r['answer_relevancy']:.2f}" if isinstance(r.get("answer_relevancy"), float) else "N/A",
                })
            st.dataframe(pd.DataFrame(pq_rows), use_container_width=True, hide_index=True)
            st.markdown("")

# ── Run info ──────────────────────────────────────────────────────────────────

_run_info = f"Strategy comparison: {timestamp}"
if cs_data:
    _run_info += f"  &middot;  Chunk-size sweep: {cs_data.get('timestamp', '')}"

st.markdown(
    f'<div style="color:#5e6d88;font-size:0.88rem;margin-top:1.5rem">'
    f"Last evaluated: {_run_info}<br>"
    f"Re-run: <code>python -m app.chunking_eval</code>  &middot;  "
    f"<code>python -m app.chunking_eval --chunk-sizes 200 400 800 1200 2000</code>"
    f"</div>",
    unsafe_allow_html=True,
)
