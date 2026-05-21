"""
InsightPDF Monitoring Dashboard.

Shows live query telemetry logged by the main UI to monitoring/queries.jsonl.
Each row is one user query — tracking retrieval score, latency, and volume over time.

Run as part of the Streamlit multi-page app:
    streamlit run app/ui.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_MONITORING_LOG = _PROJECT_ROOT / "monitoring" / "queries.jsonl"


# ── Shared CSS (minimal subset — full theme lives in ui.py) ───────────────────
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

.metric-card {
    background: #0d0d1c; border: 1px solid #1a1a2e; border-radius: 14px;
    padding: 1.25rem 1.5rem; text-align: center;
}
.metric-label {
    font-size: 0.88rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #6366f1; margin-bottom: 0.4rem;
}
.metric-value { font-size: 2.0rem; font-weight: 600; color: #e2e8f0; line-height: 1; }
.metric-sub { font-size: 0.92rem; color: #6e7d92; margin-top: 0.25rem; }
.section-title {
    font-size: 0.92rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: #8a98b0; margin: 1.75rem 0 0.75rem;
}
[data-testid="stAlert"] { border-radius: 12px !important; font-size: 0.92rem !important; }
</style>
"""

st.set_page_config(page_title="InsightPDF · Monitoring", page_icon="📊", layout="wide")
st.markdown(_CSS, unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=10)
def _load_logs() -> pd.DataFrame:
    if not _MONITORING_LOG.exists():
        return pd.DataFrame()
    rows = []
    with open(_MONITORING_LOG) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    for column in ["top_k", "score_threshold", "chunk_size", "chunk_overlap", "session_id"]:
        if column not in df.columns:
            df[column] = None
    
    # Coalesce top_score and top_1_score to support both old and new format without KeyErrors
    if not df.empty:
        if "top_1_score" in df.columns:
            if "top_score" not in df.columns:
                df["top_score"] = df["top_1_score"]
            else:
                df["top_score"] = df["top_score"].fillna(df["top_1_score"])
        elif "top_score" in df.columns:
            if "top_1_score" not in df.columns:
                df["top_1_score"] = df["top_score"]
                df["top_2_score"] = 0.0
                df["top_3_score"] = 0.0
                
    return df


# ── Page ──────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="padding:2rem 0 2rem;border-bottom:1px solid #111120;margin-bottom:2rem">
      <div style="font-size:1.5rem;font-weight:600;letter-spacing:-0.02em;
                  background:linear-gradient(120deg,#e2e8f0,#c7d2fe 55%,#a5b4fc);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  background-clip:text;line-height:1;margin-bottom:0.5rem">
        InsightPDF Monitoring
      </div>
      <div style="color:#8a98b0;font-size:0.95rem">
        Live query telemetry — retrieval quality, latency, and volume over time
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

df = _load_logs()

if df.empty:
    st.info(
        "No queries logged yet.  Ask some questions in the **InsightPDF** page first — "
        "every query is automatically recorded here."
    )
    st.stop()

# ── Summary metrics ───────────────────────────────────────────────────────────

total = len(df)
avg_score = df["avg_score"].mean()
avg_latency = df["latency_ms"].mean()
p95_latency = df["latency_ms"].quantile(0.95)
avg_chunks = df["n_chunks_retrieved"].mean()

c1, c2, c3, c4, c5 = st.columns(5)
for col, label, value, sub in [
    (c1, "Total Queries", str(total), "all time"),
    (c2, "Avg Retrieval Score", f"{avg_score:.3f}", "cosine similarity"),
    (c3, "Avg Latency", f"{avg_latency:.0f} ms", f"p95 = {p95_latency:.0f} ms"),
    (c4, "Avg Chunks / Query", f"{avg_chunks:.1f}", "retrieved per question"),
    (c5, "With LLM Answer", f"{df['has_answer'].mean():.0%}", "vs retrieval-only"),
]:
    col.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# ── Score over time ───────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Retrieval Score Over Time</div>', unsafe_allow_html=True)
st.caption(
    "Cosine similarity of the top-3 retrieved chunks. "
    "A downward trend may indicate knowledge drift or query distribution shift."
)

# Handle both old (top_score) and new (top_1_score, top_2_score, top_3_score) column formats
if "top_1_score" in df.columns:
    score_ts = df.set_index("timestamp")[["top_1_score", "top_2_score", "top_3_score"]].rename(
        columns={"top_1_score": "Top-1 score", "top_2_score": "Top-2 score", "top_3_score": "Top-3 score"}
    )
else:
    # Fallback for old data format: use top_score for top-1
    score_ts = df.set_index("timestamp")[["top_score", "avg_score"]].rename(
        columns={"top_score": "Top-1 score", "avg_score": "Avg score"}
    )
st.line_chart(score_ts, height=200)

# ── Latency over time ─────────────────────────────────────────────────────────

st.markdown('<div class="section-title">Latency Over Time (ms)</div>', unsafe_allow_html=True)
st.caption("End-to-end latency per query (retrieval + generation). Spikes indicate LLM slowdowns.")
latency_ts = df.set_index("timestamp")[["latency_ms"]].rename(columns={"latency_ms": "Latency (ms)"})
st.line_chart(latency_ts, height=180)

# ── Chunks retrieved distribution ─────────────────────────────────────────────

col_hist, col_score = st.columns(2)

with col_hist:
    st.markdown('<div class="section-title">Chunks Retrieved / Query</div>', unsafe_allow_html=True)
    st.caption("Distribution of how many chunks pass the score threshold per query.")
    hist_data = df["n_chunks_retrieved"].value_counts().sort_index().rename("count")
    st.bar_chart(hist_data, height=180)

with col_score:
    st.markdown('<div class="section-title">Score Distribution</div>', unsafe_allow_html=True)
    st.caption("Top-1 retrieval score frequency — lower scores may need threshold tuning.")
    bins = pd.cut(df["top_score"], bins=10)
    score_dist = df.groupby(bins, observed=True).size().rename("count")
    score_dist.index = [str(i) for i in score_dist.index]
    st.bar_chart(score_dist, height=180)

# ── Collection breakdown ───────────────────────────────────────────────────────

if "collection" in df.columns and df["collection"].nunique() > 1:
    st.markdown('<div class="section-title">Queries by Collection</div>', unsafe_allow_html=True)
    col_counts = df["collection"].value_counts().rename("queries")
    st.bar_chart(col_counts, height=150)

config_cols = [c for c in ["top_k", "score_threshold", "chunk_size", "chunk_overlap"] if c in df.columns]
if config_cols and df[config_cols].notna().any().any():
    st.markdown('<div class="section-title">Configuration Usage</div>', unsafe_allow_html=True)
    cfg_left, cfg_right = st.columns(2)
    with cfg_left:
        if df["chunk_size"].notna().any():
            chunk_counts = (
                df["chunk_size"]
                .dropna()
                .astype(int)
                .astype(str)
                .value_counts()
                .rename("queries")
            )
            st.caption("Queries by chunk size")
            st.bar_chart(chunk_counts, height=180)
    with cfg_right:
        if df["score_threshold"].notna().any():
            thr_counts = (
                df["score_threshold"]
                .dropna()
                .map(lambda x: f"{float(x):.2f}")
                .value_counts()
                .rename("queries")
            )
            st.caption("Queries by score threshold")
            st.bar_chart(thr_counts, height=180)

# ── Recent queries table ───────────────────────────────────────────────────────

st.markdown('<div class="section-title">Recent Queries</div>', unsafe_allow_html=True)

n_show = st.slider("Show last N queries", 5, min(100, total), min(20, total), key="n_show")
recent = df.tail(n_show).sort_values("timestamp", ascending=False).copy()
recent["time"] = recent["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
recent["latency"] = recent["latency_ms"].astype(int).astype(str) + " ms"
recent["answer?"] = recent["has_answer"].map({True: "✅", False: "🔍"})
recent["retrieval"] = recent.apply(
    lambda r: (
        f"k={int(r['top_k']) if pd.notna(r['top_k']) else '—'} · "
        f"thr={float(r['score_threshold']):.2f}" if pd.notna(r["score_threshold"])
        else f"k={int(r['top_k']) if pd.notna(r['top_k']) else '—'} · thr=—"
    ),
    axis=1,
)
recent["chunking"] = recent.apply(
    lambda r: (
        f"{int(r['chunk_size'])}/{int(r['chunk_overlap'])}"
        if pd.notna(r["chunk_size"]) and pd.notna(r["chunk_overlap"])
        else "—"
    ),
    axis=1,
)

# Handle both old (top_score) and new (top_1_score, top_2_score, top_3_score) column formats
if "top_1_score" in recent.columns:
    recent["top_scores"] = recent.apply(
        lambda r: f"{r['top_1_score']:.3f} / {r['top_2_score']:.3f} / {r['top_3_score']:.3f}",
        axis=1
    )
    display = recent[["time", "question", "top_scores", "n_chunks_retrieved", "retrieval", "chunking", "latency", "answer?"]].rename(
        columns={
            "time": "Time",
            "question": "Question",
            "top_scores": "Top 3 Scores",
            "n_chunks_retrieved": "Chunks",
            "retrieval": "Retrieval",
            "chunking": "Chunking",
            "latency": "Latency",
            "answer?": "LLM",
        }
    )
else:
    # Fallback for old data format
    recent["score"] = recent["top_score"].round(3)
    display = recent[["time", "question", "score", "n_chunks_retrieved", "retrieval", "chunking", "latency", "answer?"]].rename(
        columns={
            "time": "Time",
            "question": "Question",
            "score": "Top Score",
            "n_chunks_retrieved": "Chunks",
            "retrieval": "Retrieval",
            "chunking": "Chunking",
            "latency": "Latency",
            "answer?": "LLM",
        }
    )

st.dataframe(display, use_container_width=True, hide_index=True)

# ── Refresh hint ──────────────────────────────────────────────────────────────

st.markdown(
    '<div style="color:#5e6d88;font-size:0.88rem;margin-top:1.5rem">'
    "Data auto-refreshes every 10 seconds. Ask questions in the main page to see them here."
    "</div>",
    unsafe_allow_html=True,
)
