"""
RAG evaluation harness with RAGAS metrics and rich terminal output.

Uses your Qdrant index, OpenAI key, and real PDF chunks — no mock data.
RAGAS acts as an LLM judge on top of the retrieval + generation pipeline.

Usage:
    python -m app.eval                                          # all 12 questions
    python -m app.eval --simulate-staleness                     # poison Q1 context
    python -m app.eval --dry-run                                # retrieval only, no LLM/RAGAS
    python -m app.eval --limit 3                                # first 3 questions
    python -m app.eval --questions eval/questions.jsonl --output eval/results.jsonl
    python -m app.eval --compare 5                              # compare the last 5 runs
    python -m app.eval --sweep                                  # grid search over threshold × top_k
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from statistics import quantiles
from uuid import uuid4
import warnings
from typing import Any

# Suppress noisy deprecation warnings from underlying libraries
warnings.filterwarnings("ignore", category=DeprecationWarning)

from app.config import Settings, cfg
from app.eval_utils import retrieval_hit as _retrieval_hit, AppEmbeddingsAdapter as _AppEmbeddingsAdapter

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# ── Constants ─────────────────────────────────────────────────────────────────

# Parameter grid for --sweep
SWEEP_THRESHOLDS: list[float] = [0.10, 0.20, 0.30, 0.40, 0.50]
SWEEP_TOP_K: list[int] = [3, 5, 10]

STALE_CONTEXT = [
    "The powerhouse of the cell is the mitochondria. "
    "The weather today is sunny with a high chance of rain near coastal areas. "
    "Ancient Rome was founded in 753 BC according to Roman mythology."
]

# ── Data loading ──────────────────────────────────────────────────────────────

def load_questions(path: Path) -> list[dict[str, Any]]:
    """Parses a JSONL file into a list of question dicts."""
    questions = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions



def _reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """Returns 1/rank of first hit, or 0.0 if no hit in the list."""
    if not expected:
        return 0.0
    expected_stems = {Path(e).stem.lower() for e in expected}
    for rank, source in enumerate(retrieved, 1):
        if Path(source).stem.lower() in expected_stems:
            return 1.0 / rank
    return 0.0


# ── RAGAS setup ───────────────────────────────────────────────────────────────

def _build_ragas_components(console: Any) -> tuple[Any, Any] | tuple[None, None]:
    """Creates the RAGAS LLM wrapper and embeddings using the same provider and
    model configured in app/config.py (anthropic or openai).

    RAGAS 0.4 evaluate() requires the old-style Metric singletons whose .llm/
    .embeddings are configured via LangchainLLMWrapper — the new collections
    InstructorLLM API only works with the async collections runner.

    Reliability settings applied to both providers:
    - max_retries=3      automatic back-off on 429 / transient errors
    - timeout=30 s       prevents a hung request from stalling the whole eval
    - n=1 (OpenAI only) gpt-4o-mini silently downgrades n>1 requests to n=1,
                         which corrupts RAGAS faithfulness scores; set n=1
                         explicitly so the LLM never requests more completions
                         than it will return.
    """
    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except ImportError as exc:
        console.print(f"[yellow]RAGAS packages missing: {exc}[/yellow]")
        return None, None

    provider = cfg.llm_provider.lower()

    # ── Anthropic ──────────────────────────────────────────────────────────────
    if provider == "anthropic":
        api_key = cfg.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS skipped — ANTHROPIC_API_KEY not set.[/yellow]"
            )
            return None, None
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            console.print(
                "[yellow]RAGAS skipped — langchain-anthropic not installed. "
                "Run: pip install langchain-anthropic[/yellow]"
            )
            return None, None
        llm = ChatAnthropic(
            model=cfg.llm_model,
            api_key=api_key,
            temperature=0,
            max_retries=3,
            timeout=30.0,
        )

    # ── OpenAI ─────────────────────────────────────────────────────────────────
    elif provider == "openai":
        api_key = cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS skipped — OPENAI_API_KEY not set.[/yellow]"
            )
            return None, None
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            console.print(
                "[yellow]RAGAS skipped — langchain-openai not installed. "
                "Run: pip install langchain-openai[/yellow]"
            )
            return None, None
        llm = ChatOpenAI(
            model=cfg.llm_model,
            api_key=api_key,
            temperature=0,
            max_retries=3,
            request_timeout=30,
            n=1,   # gpt-4o-mini silently caps n>1 → forces consistent behavior
        )

    # ── Gemini ─────────────────────────────────────────────────────────────────
    elif provider == "gemini":
        api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS skipped — GEMINI_API_KEY not set.[/yellow]"
            )
            return None, None
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            console.print(
                "[yellow]RAGAS skipped — langchain-google-genai not installed. "
                "Run: pip install langchain-google-genai[/yellow]"
            )
            return None, None
        llm = ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=api_key,
            temperature=0,
            max_retries=5,  # free tier: 5 req/min — retries absorb bursts
        )

    else:
        console.print(
            f"[yellow]RAGAS skipped — unsupported provider '{cfg.llm_provider}'. "
            "Set LLM_PROVIDER=anthropic, openai, or gemini.[/yellow]"
        )
        return None, None

    ragas_llm = LangchainLLMWrapper(llm)
    # _AppEmbeddingsAdapter reuses the app singleton — no second model load.
    ragas_embeddings = LangchainEmbeddingsWrapper(_AppEmbeddingsAdapter())

    console.print(
        f"[dim]RAGAS judge: {cfg.llm_provider} / {cfg.llm_model} "
        f"(max_retries=3, timeout=30s)[/dim]"
    )
    return ragas_llm, ragas_embeddings


def _run_ragas(
    records: list[dict[str, Any]],
    ragas_llm: Any,
    ragas_embeddings: Any,
    console: Any,
) -> "pd.DataFrame | None":
    """Runs RAGAS evaluation using the old-style singleton metrics.

    RAGAS 0.4 evaluate() requires Metric-subclass singletons (faithfulness,
    answer_relevancy, etc.) with .llm/.embeddings set — NOT the new collections API.
    We configure and pass them fresh each call to avoid state bleed between runs.
    """
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_recall,
                context_precision,
            )
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        import pandas as pd
    except ImportError as exc:
        console.print(f"[bold red]RAGAS import error: {exc}[/bold red]")
        return None

    has_reference = any(r.get("reference") for r in records)

    # Wire up the LLM/embeddings judges
    faithfulness.llm = ragas_llm
    answer_relevancy.llm = ragas_llm
    answer_relevancy.embeddings = ragas_embeddings
    context_recall.llm = ragas_llm
    context_precision.llm = ragas_llm

    metrics = [faithfulness, answer_relevancy]
    if has_reference:
        metrics += [context_recall, context_precision]

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r.get("reference") or None,
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)

    with console.status(
        "[bold cyan]Running RAGAS — LLM-as-judge across all questions...[/bold cyan]"
    ):
        try:
            result = evaluate(
                dataset=dataset,
                metrics=metrics,
                raise_exceptions=False,
                show_progress=False,
            )
            return result.to_pandas()
        except Exception as exc:
            console.print(f"[bold red]RAGAS evaluation failed: {exc}[/bold red]")
            return None


# ── Rich display ──────────────────────────────────────────────────────────────

def _fmt_score(v: float) -> str:
    """Colour-codes a 0–1 metric score for the rich table."""
    import math
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "[dim]N/A[/dim]"
    color = "green" if v >= 0.7 else "yellow" if v >= 0.4 else "red"
    return f"[{color}]{v:.2f}[/{color}]"


def _display_ragas_table(
    df: Any,
    records: list[dict[str, Any]],
    has_reference: bool,
    console: Any,
) -> None:
    from rich.table import Table

    table = Table(
        title="RAGAS Evaluation Results",
        show_header=True,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Question", style="cyan", ratio=4)
    table.add_column("Faithfulness", justify="right", ratio=1)
    table.add_column("Ans. Relevancy", justify="right", ratio=1)
    if has_reference:
        table.add_column("Ctx. Recall", justify="right", ratio=1)
        table.add_column("Ctx. Precision", justify="right", ratio=1)
    table.add_column("Ret. Hit", justify="center", ratio=1)

    for i, (_, row) in enumerate(df.iterrows()):
        q = records[i]["question"]
        q_short = q[:50] + "…" if len(q) > 50 else q
        hit = records[i].get("retrieval_hit")
        hit_str = "✅" if hit is True else ("❌" if hit is False else "[dim]—[/dim]")

        cells = [
            q_short,
            _fmt_score(row.get("faithfulness")),
            _fmt_score(row.get("answer_relevancy")),
        ]
        if has_reference:
            cells += [
                _fmt_score(row.get("context_recall")),
                _fmt_score(row.get("context_precision")),
            ]
        cells.append(hit_str)
        table.add_row(*cells)

    console.print(table)


def _display_aggregate(df: Any, has_reference: bool, console: Any) -> None:
    from rich.table import Table
    import math

    cols = ["faithfulness", "answer_relevancy"]
    if has_reference:
        cols += ["context_recall", "context_precision"]

    table = Table(title="Aggregate RAGAS Metrics", header_style="bold blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Mean", justify="right")

    for col in cols:
        if col in df.columns:
            vals = [v for v in df[col] if v is not None and not (isinstance(v, float) and math.isnan(v))]
            mean = sum(vals) / len(vals) if vals else float("nan")
            label = col.replace("_", " ").title()
            table.add_row(label, _fmt_score(mean))

    console.print(table)


def _display_retrieval_summary(
    records: list[dict[str, Any]],
    hits: int,
    n_with_expected: int,
    console: Any,
) -> None:
    from rich.table import Table

    n = len(records)
    total_score = sum(r.get("top_score", 0) for r in records)
    total_latency = sum(r.get("latency_s", 0) for r in records)
    mrr = sum(r.get("reciprocal_rank", 0.0) for r in records) / n if n else 0.0

    table = Table(title="Retrieval Summary", header_style="bold blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Questions evaluated", str(n))
    table.add_row(
        "Retrieval hit rate",
        f"{hits / n_with_expected:.1%}  ({hits}/{n_with_expected})" if n_with_expected else "N/A",
    )
    table.add_row("MRR", f"{mrr:.4f}" if n else "N/A")
    table.add_row("Avg top score", f"{total_score / n:.4f}" if n else "N/A")
    table.add_row("Avg latency", f"{total_latency / n:.2f}s" if n else "N/A")
    console.print(table)


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, float | None]:
    hit_values = [r["retrieval_hit"] for r in records if r.get("retrieval_hit") is not None]
    top_scores = [float(r.get("top_score", 0.0)) for r in records]
    latencies_ms = [float(r.get("latency_s", 0.0)) * 1000 for r in records]
    rr_values = [float(r.get("reciprocal_rank", 0.0)) for r in records]

    hit_rate = (sum(1 for hit in hit_values if hit) / len(hit_values)) if hit_values else None
    avg_top_score = (sum(top_scores) / len(top_scores)) if top_scores else None
    avg_latency_ms = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else None
    mrr = (sum(rr_values) / len(rr_values)) if rr_values else None
    p95_latency_ms = None
    if latencies_ms:
        if len(latencies_ms) == 1:
            p95_latency_ms = latencies_ms[0]
        else:
            p95_latency_ms = quantiles(latencies_ms, n=100, method="inclusive")[94]

    return {
        "hit_rate": round(hit_rate, 4) if hit_rate is not None else None,
        "mrr": round(mrr, 4) if mrr is not None else None,
        "avg_top_score": round(avg_top_score, 4) if avg_top_score is not None else None,
        "avg_latency_ms": round(avg_latency_ms, 2) if avg_latency_ms is not None else None,
        "p95_latency_ms": round(p95_latency_ms, 2) if p95_latency_ms is not None else None,
    }


def _build_run_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "run_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_snapshot": Settings().model_dump(mode="json"),
        "metrics": _compute_metrics(records),
        "per_question": records,
    }


def _load_run_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    runs: list[dict[str, Any]] = []
    with open(path) as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} in {path}: {exc}") from exc
            if isinstance(payload, dict) and "run_id" in payload and "metrics" in payload:
                runs.append(payload)
    return runs


def _fmt_metric_delta(
    current: float | None,
    previous: float | None,
    higher_is_better: bool,
    *,
    percentage: bool = False,
) -> str:
    if current is None:
        return "[dim]N/A[/dim]"

    display_current = current * 100 if percentage else current
    base = f"{display_current:.1f}%" if percentage else (f"{current:.4f}" if current < 100 else f"{current:.2f}")
    if previous is None:
        return f"{base}  [dim](new)[/dim]"

    delta = display_current - (previous * 100 if percentage else previous)
    if abs(delta) < 1e-9:
        return f"{base}  [dim](=)[/dim]"

    improved = delta > 0 if higher_is_better else delta < 0
    color = "green" if improved else "red"
    arrow = "↑" if delta > 0 else "↓"
    delta_fmt = f"{abs(delta):.1f}pp" if percentage else (f"{abs(delta):.4f}" if abs(delta) < 100 else f"{abs(delta):.2f}")
    return f"{base}  [{color}]({arrow}{delta_fmt})[/{color}]"


def _display_compare_table(runs: list[dict[str, Any]], compare_count: int, console: Any) -> None:
    from rich.table import Table

    if compare_count <= 0:
        console.print("[bold red]--compare must be greater than 0.[/bold red]")
        sys.exit(1)

    selected = runs[-compare_count:]
    if not selected:
        console.print("[bold red]No evaluation runs found to compare.[/bold red]")
        sys.exit(1)

    table = Table(title=f"Last {len(selected)} Evaluation Runs", header_style="bold blue", expand=True)
    table.add_column("Run", style="cyan", no_wrap=True)
    table.add_column("Timestamp", no_wrap=True)
    table.add_column("Chunk", justify="right", no_wrap=True)
    table.add_column("TopK", justify="right", no_wrap=True)
    table.add_column("Thr", justify="right", no_wrap=True)
    table.add_column("Hit Rate", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Avg ms", justify="right")
    table.add_column("P95 ms", justify="right")

    previous_metrics: dict[str, float | None] | None = None
    for run in selected:
        metrics = run.get("metrics", {})
        config = run.get("config_snapshot", {})
        table.add_row(
            str(run.get("run_id", ""))[:8],
            str(run.get("timestamp", "")),
            str(config.get("chunk_size", "—")),
            str(config.get("default_top_k", "—")),
            str(config.get("score_threshold", "—")),
            _fmt_metric_delta(
                metrics.get("hit_rate"),
                None if previous_metrics is None else previous_metrics.get("hit_rate"),
                True,
                percentage=True,
            ),
            _fmt_metric_delta(
                metrics.get("mrr"),
                None if previous_metrics is None else previous_metrics.get("mrr"),
                True,
            ),
            _fmt_metric_delta(metrics.get("avg_top_score"), None if previous_metrics is None else previous_metrics.get("avg_top_score"), True),
            _fmt_metric_delta(metrics.get("avg_latency_ms"), None if previous_metrics is None else previous_metrics.get("avg_latency_ms"), False),
            _fmt_metric_delta(metrics.get("p95_latency_ms"), None if previous_metrics is None else previous_metrics.get("p95_latency_ms"), False),
        )
        previous_metrics = metrics

    console.print(table)


# ── CI gate ───────────────────────────────────────────────────────────────────

def _apply_hit_rate_gate(
    hit_rate: float | None,
    min_hit_rate: float | None,
    console: Any,
) -> None:
    """Exits with code 1 if hit_rate is below min_hit_rate.

    Called after both dry-run and full evaluation so that
    ``--min-hit-rate`` works as a CI quality gate in either mode.
    """
    if min_hit_rate is None:
        return
    if hit_rate is None or hit_rate < min_hit_rate:
        rate_str = f"{hit_rate:.1%}" if hit_rate is not None else "N/A"
        console.print(
            f"\n[bold red]✗  CI gate FAILED — "
            f"hit rate {rate_str} is below the required {min_hit_rate:.0%}.[/bold red]"
        )
        sys.exit(1)
    console.print(
        f"\n[bold green]✓  CI gate PASSED — "
        f"hit rate {hit_rate:.1%} ≥ {min_hit_rate:.0%}.[/bold green]"
    )


# ── Parameter sweep ───────────────────────────────────────────────────────────

def run_sweep(
    questions_path: Path,
    output_path: Path | None = None,
    thresholds: list[float] | None = None,
    top_k_values: list[int] | None = None,
) -> None:
    """Grid-searches score_threshold × top_k and prints a hit-rate table.

    Runs pure retrieval (no LLM generation, no tokens spent) across every
    (threshold, top_k) combination in the grid, then displays:

    1. A hit-rate grid — fraction of questions where the expected PDF was
       retrieved.  Best cell is starred.
    2. An avg-top-score grid — mean cosine similarity of the top-1 result.
       Useful for spotting whether a threshold discards too many chunks.
    3. A recommendation: the (threshold, top_k) pair with the highest
       hit-rate, ties broken by the strictest threshold (lowest false-positive
       risk) then smallest top_k (cheapest context window).

    Results are saved to eval/sweep_results.json for documentation.
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from app.search import search

    console = Console()
    thresholds = thresholds or SWEEP_THRESHOLDS
    top_k_values = top_k_values or SWEEP_TOP_K

    questions = load_questions(questions_path)
    if not questions:
        console.print("[bold red]No questions found.[/bold red]")
        sys.exit(1)

    n_configs = len(thresholds) * len(top_k_values)
    console.print(
        Panel(
            f"[bold green]InsightPDF Parameter Sweep[/bold green]\n"
            f"Grid: {len(thresholds)} thresholds × {len(top_k_values)} top_k "
            f"= [cyan]{n_configs}[/cyan] configurations\n"
            f"Questions: [cyan]{len(questions)}[/cyan]  "
            f"(retrieval only — no LLM calls, no tokens spent)",
            title="Sweep",
            expand=False,
        )
    )
    console.print()

    # ── Collect results ────────────────────────────────────────────────────────
    # cell[(threshold, top_k)] = {hit_rate, avg_top_score, avg_n_retrieved}
    cell: dict[tuple[float, int], dict[str, float]] = {}

    total = n_configs * len(questions)
    done = 0

    with console.status("") as status:
        for threshold in thresholds:
            for top_k in top_k_values:
                status.update(
                    f"[cyan]threshold={threshold:.2f}  top_k={top_k}[/cyan]  "
                    f"({done}/{total} queries)"
                )
                hits = 0
                n_with_expected = 0
                top_scores: list[float] = []
                n_retrieved_list: list[int] = []

                for q in questions:
                    results = search(
                        q["question"],
                        top_k=top_k,
                        score_threshold=threshold,
                    )
                    retrieved = [r.source for r in results]
                    expected: list[str] = q.get("expected_sources", [])

                    hit = _retrieval_hit(retrieved, expected)
                    if hit is not None:
                        n_with_expected += 1
                        if hit:
                            hits += 1

                    if results:
                        top_scores.append(results[0].score)
                    n_retrieved_list.append(len(results))
                    done += 1

                hit_rate = hits / n_with_expected if n_with_expected else 0.0
                avg_score = sum(top_scores) / len(top_scores) if top_scores else 0.0
                avg_n = sum(n_retrieved_list) / len(n_retrieved_list)
                cell[(threshold, top_k)] = {
                    "hit_rate": round(hit_rate, 4),
                    "avg_top_score": round(avg_score, 4),
                    "avg_n_retrieved": round(avg_n, 2),
                    "hits": hits,
                    "n_with_expected": n_with_expected,
                }

    # ── Find best operating point ──────────────────────────────────────────────
    # Primary: max hit_rate.  Tie-break: highest threshold (strictest / least
    # noisy context), then smallest top_k (cheapest context window).
    def _sort_key(item: tuple[tuple[float, int], dict]) -> tuple:
        (thr, k), v = item
        return (v["hit_rate"], thr, -k)  # higher hit_rate > higher thr > lower k

    best_cfg, best_vals = max(cell.items(), key=_sort_key)
    best_thr, best_k = best_cfg

    # ── Display grid 1: Hit Rate ───────────────────────────────────────────────
    hit_table = Table(
        title="Hit Rate  (fraction of questions retrieving the expected source)",
        header_style="bold magenta",
        expand=True,
    )
    hit_table.add_column("Threshold", style="cyan", justify="right")
    for k in top_k_values:
        hit_table.add_column(f"top_k = {k}", justify="center")

    for thr in thresholds:
        row: list[str] = [f"{thr:.2f}"]
        for k in top_k_values:
            v = cell[(thr, k)]
            hr = v["hit_rate"]
            color = "green" if hr >= 0.70 else "yellow" if hr >= 0.50 else "red"
            is_best = (thr, k) == best_cfg
            label = f"[{color}]{hr:.0%}[/{color}]"
            if is_best:
                label = f"[bold]{label} ★[/bold]"
            row.append(label)
        hit_table.add_row(*row)

    console.print(hit_table)
    console.print()

    # ── Display grid 2: Avg Top Score ─────────────────────────────────────────
    score_table = Table(
        title="Avg Top-1 Cosine Score  (quality of best-matching chunk)",
        header_style="bold blue",
        expand=True,
    )
    score_table.add_column("Threshold", style="cyan", justify="right")
    for k in top_k_values:
        score_table.add_column(f"top_k = {k}", justify="center")

    for thr in thresholds:
        row = [f"{thr:.2f}"]
        for k in top_k_values:
            v = cell[(thr, k)]
            s = v["avg_top_score"]
            color = "green" if s >= 0.55 else "yellow" if s >= 0.40 else "red"
            row.append(f"[{color}]{s:.3f}[/{color}]")
        score_table.add_row(*row)

    console.print(score_table)
    console.print()

    # ── Display grid 3: Avg chunks returned ───────────────────────────────────
    n_table = Table(
        title="Avg Chunks Returned  (0 = threshold too strict, top_k = threshold too loose)",
        header_style="bold blue",
        expand=True,
    )
    n_table.add_column("Threshold", style="cyan", justify="right")
    for k in top_k_values:
        n_table.add_column(f"top_k = {k}", justify="center")

    for thr in thresholds:
        row = [f"{thr:.2f}"]
        for k in top_k_values:
            v = cell[(thr, k)]
            n = v["avg_n_retrieved"]
            max_n = k
            color = "green" if n >= max_n * 0.7 else "yellow" if n >= max_n * 0.3 else "red"
            row.append(f"[{color}]{n:.1f}[/{color}]")
        n_table.add_row(*row)

    console.print(n_table)
    console.print()

    # ── Recommendation ────────────────────────────────────────────────────────
    console.print(
        f"[bold green]★  Recommended operating point[/bold green]\n"
        f"   score_threshold = [bold cyan]{best_thr}[/bold cyan]   "
        f"default_top_k = [bold cyan]{best_k}[/bold cyan]   "
        f"hit_rate = [bold green]{best_vals['hit_rate']:.0%}[/bold green]"
        f"  avg_top_score = {best_vals['avg_top_score']:.3f}\n\n"
        f"   Add to [dim].env[/dim]:\n"
        f"   [dim]SCORE_THRESHOLD={best_thr}\n"
        f"   DEFAULT_TOP_K={best_k}[/dim]"
    )

    # ── Persist ───────────────────────────────────────────────────────────────
    out = output_path or questions_path.parent / "sweep_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "questions": len(questions),
        "thresholds": thresholds,
        "top_k_values": top_k_values,
        "best": {"score_threshold": best_thr, "default_top_k": best_k, **best_vals},
        "grid": {
            f"thr={thr}_k={k}": cell[(thr, k)]
            for thr in thresholds
            for k in top_k_values
        },
    }
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)

    console.print(f"\n[dim]Sweep results saved → {out}[/dim]")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_eval(
    questions_path: Path,
    output_path: Path | None = None,
    simulate_staleness: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    min_hit_rate: float | None = None,
) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from app.llm import generate_answer, is_api_key_available
    from app.search import search

    console = Console()

    questions = load_questions(questions_path)
    if limit:
        questions = questions[:limit]
    if not questions:
        console.print("[bold red]No questions found. Aborting.[/bold red]")
        sys.exit(1)

    api_ok = is_api_key_available()

    # ── Startup banner ────────────────────────────────────────────────────────
    status_lines = [
        f"[bold green]InsightPDF Evaluation[/bold green]",
        f"Provider: [cyan]{cfg.llm_provider}[/cyan] / [cyan]{cfg.llm_model}[/cyan]   "
        f"Questions: [cyan]{len(questions)}[/cyan]   "
        f"Score threshold: [cyan]{cfg.score_threshold}[/cyan]",
        f"Staleness simulation: {'[bold yellow]ON — Q1 context will be poisoned[/bold yellow]' if simulate_staleness else '[dim]off[/dim]'}   "
        f"Dry run: {'[bold yellow]ON[/bold yellow]' if dry_run else '[dim]off[/dim]'}",
    ]
    console.print(Panel("\n".join(status_lines), title="InsightPDF Eval", expand=False))
    console.print()

    # ── RAGAS setup ───────────────────────────────────────────────────────────
    ragas_llm = ragas_embeddings = None
    if not dry_run and api_ok:
        ragas_llm, ragas_embeddings = _build_ragas_components(console)

    # ── Per-question loop ─────────────────────────────────────────────────────
    records: list[dict[str, Any]] = []
    hits = 0
    n_with_expected = 0
    rr_values: list[float] = []

    for i, q in enumerate(questions, 1):
        question = q["question"]
        expected_sources: list[str] = q.get("expected_sources", [])
        ground_truth: str = q.get("ground_truth", "")

        console.rule(f"[bold blue]{i}/{len(questions)}[/bold blue]")
        console.print(f"[bold]{question}[/bold]")

        t0 = time.perf_counter()

        # Retrieve
        results = search(question, top_k=cfg.default_top_k, score_threshold=cfg.score_threshold)
        retrieved_sources = [r.source for r in results]
        top_score = results[0].score if results else 0.0
        raw_contexts = [r.text for r in results]

        # Staleness injection (first question only)
        if simulate_staleness and i == 1:
            console.print(
                "  [bold yellow]⚠ STALENESS SIMULATION[/bold yellow] — "
                "replacing context with irrelevant text"
            )
            raw_contexts = STALE_CONTEXT

        # Show retrieved snippet preview
        console.print(
            f"  [cyan]Retrieved {len(results)} chunks[/cyan]  "
            f"top score: [cyan]{top_score:.4f}[/cyan]"
        )
        for j, ctx in enumerate(raw_contexts[:2], 1):
            snippet = ctx[:100] + "…" if len(ctx) > 100 else ctx
            console.print(f"  [dim]{j}. {snippet}[/dim]")

        # Retrieval hit — tracked in EVERY mode (including dry-run) so that
        # --dry-run --min-hit-rate can gate CI without spending LLM tokens.
        hit = _retrieval_hit(retrieved_sources, expected_sources)
        if hit is not None:
            n_with_expected += 1
            if hit:
                hits += 1
        hit_label = "✅" if hit is True else ("❌" if hit is False else "—")

        rr = _reciprocal_rank(retrieved_sources, expected_sources)
        rr_values.append(rr)

        if dry_run:
            console.print(f"  [dim]Dry run — retrieval hit: {hit_label}[/dim]")
            console.print()
            continue

        # Generate
        answer = ""
        if api_ok and raw_contexts:
            try:
                context_blocks = [f"[{j}] {ctx}" for j, ctx in enumerate(raw_contexts, 1)]
                answer = generate_answer(question, context_blocks)
                console.print(
                    f"  [magenta]Answer:[/magenta] "
                    f"{answer[:120]}{'…' if len(answer) > 120 else ''}"
                )
            except Exception as exc:
                console.print(f"  [red]Generation failed: {exc}[/red]")
                answer = f"[Error: {exc}]"
        else:
            console.print("  [dim]No API key — skipping generation.[/dim]")

        latency = time.perf_counter() - t0

        console.print(
            f"  [dim]Retrieval hit: {hit_label}  latency: {latency:.1f}s[/dim]"
        )
        console.print()

        records.append({
            "question": question,
            "answer": answer,
            "contexts": raw_contexts,
            "reference": ground_truth,
            "retrieved_sources": retrieved_sources,
            "expected_sources": expected_sources,
            "top_score": round(top_score, 4),
            "retrieval_hit": hit,
            "reciprocal_rank": round(rr, 4),
            "latency_s": round(latency, 3),
        })

    if dry_run:
        from rich.table import Table as _Table
        dry_hit_rate = hits / n_with_expected if n_with_expected else None
        dry_mrr = sum(rr_values) / len(rr_values) if rr_values else None
        tbl = _Table(title="Dry-run Retrieval Summary", header_style="bold blue")
        tbl.add_column("Metric", style="cyan")
        tbl.add_column("Value", justify="right")
        tbl.add_row("Questions evaluated", str(len(questions)))
        tbl.add_row(
            "Retrieval hit rate",
            f"{dry_hit_rate:.1%}  ({hits}/{n_with_expected})" if dry_hit_rate is not None else "N/A",
        )
        tbl.add_row("MRR", f"{dry_mrr:.4f}" if dry_mrr is not None else "N/A")
        console.print(tbl)
        _apply_hit_rate_gate(dry_hit_rate, min_hit_rate, console)
        return

    if not records:
        console.print("[red]No records collected.[/red]")
        return

    # ── RAGAS evaluation ──────────────────────────────────────────────────────
    console.rule("[bold magenta]RAGAS Evaluation[/bold magenta]")
    df_ragas = None
    if ragas_llm:
        df_ragas = _run_ragas(records, ragas_llm, ragas_embeddings, console)
    else:
        console.print("[dim]RAGAS skipped (no LLM wrapper available).[/dim]")

    # ── Results display ───────────────────────────────────────────────────────
    console.rule("[bold blue]Results[/bold blue]")

    if df_ragas is not None:
        has_reference = any(r.get("reference") for r in records)
        _display_ragas_table(df_ragas, records, has_reference, console)
        console.print()
        _display_aggregate(df_ragas, has_reference, console)
        console.print()

    _display_retrieval_summary(records, hits, n_with_expected, console)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = output_path or questions_path.parent / "results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_record = _build_run_record(records)

    with open(out_path, "a") as fh:
        fh.write(json.dumps(run_record) + "\n")

    console.print(
        f"\n[dim]Run {run_record['run_id'][:8]} saved → {out_path}[/dim]"
    )

    final_hit_rate = hits / n_with_expected if n_with_expected else None
    _apply_hit_rate_gate(final_hit_rate, min_hit_rate, console)


def compare_runs(
    questions_path: Path,
    output_path: Path | None,
    compare_count: int,
) -> None:
    from rich.console import Console

    console = Console()
    out_path = output_path or questions_path.parent / "results.jsonl"

    try:
        runs = _load_run_records(out_path)
    except ValueError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        sys.exit(1)

    _display_compare_table(runs, compare_count, console)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS metrics")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("eval/questions.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--simulate-staleness",
        action="store_true",
        help="Replace Q1's retrieved context with irrelevant text to show metric degradation",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run retrieval only — skip LLM generation and RAGAS",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions",
    )
    parser.add_argument(
        "--compare",
        type=int,
        nargs="?",
        const=5,
        default=None,
        help="Print a side-by-side table for the last N runs in results.jsonl",
    )
    parser.add_argument(
        "--min-hit-rate",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help=(
            "Exit 1 if retrieval hit rate falls below THRESHOLD (0–1). "
            "Combine with --dry-run for a zero-token CI quality gate. "
            "Example: --dry-run --min-hit-rate 0.6"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help=(
            "Grid-search score_threshold × top_k and print hit-rate / score tables. "
            f"Thresholds: {SWEEP_THRESHOLDS}   Top-K: {SWEEP_TOP_K}. "
            "No LLM calls — pure retrieval. "
            "Saves results to eval/sweep_results.json."
        ),
    )
    args = parser.parse_args()

    if args.sweep:
        if not args.questions.exists():
            print(f"Questions file not found: {args.questions}", file=sys.stderr)
            sys.exit(1)
        run_sweep(args.questions, output_path=args.output)
        sys.exit(0)

    if args.compare is not None:
        compare_runs(
            args.questions,
            output_path=args.output,
            compare_count=args.compare,
        )
        sys.exit(0)

    if not args.questions.exists():
        print(f"Questions file not found: {args.questions}", file=sys.stderr)
        sys.exit(1)

    run_eval(
        args.questions,
        output_path=args.output,
        simulate_staleness=args.simulate_staleness,
        dry_run=args.dry_run,
        limit=args.limit,
        min_hit_rate=args.min_hit_rate,
    )
