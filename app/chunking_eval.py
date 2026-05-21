"""
Chunking strategy comparison with RAGAS metrics.

Runs the SAME questions against THREE chunking strategies — fixed, sentence, and
paragraph — keeping every other parameter constant (embedding model, LLM, top_k,
score_threshold, questions).  Only the chunking algorithm changes.

Each strategy gets its own Qdrant collection:
    regulatory_docs_fixed      — naive character sliding window (baseline)
    regulatory_docs_sentence   — sentence-boundary accumulation
    regulatory_docs_paragraph  — paragraph-aware (default, matches the UI)

Results are saved to eval/chunking_comparison.json so the monitoring page can
display them without re-running the eval.

Chunk-size sweep
----------------
Pass ``--chunk-sizes 200 400 800 1200 2000`` to test how chunk size affects
retrieval quality.  A sweep uses a single strategy (default: paragraph) and
varies only the chunk_size, keeping overlap proportional (≈19 % of chunk_size).
Results are saved to eval/chunk_size_comparison.json.

Usage
-----
    python -m app.chunking_eval                        # full run (re-index + RAGAS)
    python -m app.chunking_eval --no-reindex           # skip ingestion, use existing
    python -m app.chunking_eval --dry-run              # retrieval only, no LLM/RAGAS
    python -m app.chunking_eval --limit 3              # first 3 questions only
    python -m app.chunking_eval --questions path/to/q.jsonl
    python -m app.chunking_eval --chunk-sizes 200 400 800 1200 2000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from app.config import cfg
from app.eval_utils import retrieval_hit as _retrieval_hit, AppEmbeddingsAdapter as _AppEmbeddingsAdapter
from app.text_processing import CHUNKING_STRATEGIES

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
DEFAULT_OUTPUT = Path("eval/chunking_comparison.json")
DEFAULT_CHUNK_SIZE_OUTPUT = Path("eval/chunk_size_comparison.json")

# Default chunk sizes for sweep — spans tiny to very large to reveal the trade-off curve
DEFAULT_CHUNK_SIZES: list[int] = [200, 400, 800, 1200, 2000]

# One named collection per strategy — the main collection is left untouched.
STRATEGY_COLLECTIONS: dict[str, str] = {
    "fixed": "regulatory_docs_fixed",
    "sentence": "regulatory_docs_sentence",
    "paragraph": "regulatory_docs_paragraph",
}

# Human-readable explanation of why each strategy performs as it does on
# regulatory document corpora.  Shown in the results table and saved to JSON.
STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "fixed": (
        "Naive character sliding window — splits text every N characters regardless "
        "of sentence or paragraph boundaries.  Frequently cuts mid-sentence and "
        "severs article sub-provisions from their parent obligation, producing "
        "incoherent chunks and lower retrieval precision on regulatory text."
    ),
    "sentence": (
        "Accumulates complete sentences up to chunk_size.  Never cuts mid-sentence, "
        "but ignores article/paragraph structure: related sub-provisions and "
        "definitions that belong to the same article may end up in different chunks, "
        "reducing context cohesion for multi-part regulatory obligations."
    ),
    "paragraph": (
        "Accumulates whole paragraphs up to chunk_size (current default).  Keeps "
        "semantically related content together — well-suited for regulatory text where "
        "each article or numbered provision groups an obligation with its conditions "
        "and exceptions.  Typically best faithfulness and context precision on "
        "structured regulatory corpora."
    ),
}


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_questions(path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


# ── RAGAS helpers ─────────────────────────────────────────────────────────────

def _build_ragas_components(console: Any) -> tuple[Any, Any] | tuple[None, None]:
    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except ImportError as exc:
        console.print(f"[yellow]RAGAS not available: {exc}[/yellow]")
        return None, None

    provider = cfg.llm_provider.lower()

    if provider == "anthropic":
        api_key = cfg.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            console.print("[yellow]RAGAS skipped — ANTHROPIC_API_KEY not set.[/yellow]")
            return None, None
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            console.print("[yellow]langchain-anthropic not installed.[/yellow]")
            return None, None
        lc_llm = ChatAnthropic(model=cfg.llm_model, api_key=api_key, temperature=0, max_retries=3, timeout=30.0)

    elif provider == "openai":
        api_key = cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            console.print("[yellow]RAGAS skipped — OPENAI_API_KEY not set.[/yellow]")
            return None, None
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            console.print("[yellow]langchain-openai not installed.[/yellow]")
            return None, None
        lc_llm = ChatOpenAI(model=cfg.llm_model, api_key=api_key, temperature=0, max_retries=3, request_timeout=30, n=1)

    elif provider == "gemini":
        api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            console.print("[yellow]RAGAS skipped — GEMINI_API_KEY not set.[/yellow]")
            return None, None
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            console.print("[yellow]langchain-google-genai not installed — run: pip install langchain-google-genai[/yellow]")
            return None, None
        lc_llm = ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=api_key,
            temperature=0,
            max_retries=5,  # free tier: 5 req/min — retries absorb bursts
        )

    else:
        console.print(f"[yellow]RAGAS skipped — unsupported provider '{cfg.llm_provider}'.[/yellow]")
        return None, None

    ragas_llm = LangchainLLMWrapper(lc_llm)

    # Reuse app's embedding singleton to avoid loading a second model
    from ragas.embeddings import LangchainEmbeddingsWrapper

    ragas_embeddings = LangchainEmbeddingsWrapper(_AppEmbeddingsAdapter())
    return ragas_llm, ragas_embeddings


def _run_ragas_batch(
    records: list[dict[str, Any]],
    ragas_llm: Any,
    ragas_embeddings: Any,
    console: Any,
) -> dict[str, list[float | None]] | None:
    try:
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
    except ImportError as exc:
        console.print(f"[red]RAGAS import error: {exc}[/red]")
        return None

    has_ref = any(r.get("reference") for r in records)
    faithfulness.llm = ragas_llm
    answer_relevancy.llm = ragas_llm
    answer_relevancy.embeddings = ragas_embeddings
    context_recall.llm = ragas_llm
    context_precision.llm = ragas_llm

    metrics = [faithfulness, answer_relevancy]
    if has_ref:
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

    with console.status("[cyan]RAGAS: LLM-as-judge scoring…[/cyan]"):
        try:
            result = evaluate(dataset=dataset, metrics=metrics, raise_exceptions=False, show_progress=False)
            df = result.to_pandas()
        except Exception as exc:
            console.print(f"[red]RAGAS failed: {exc}[/red]")
            return None

    def _col(name: str) -> list[float | None]:
        if name not in df.columns:
            return [None] * len(records)
        return [None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v) for v in df[name]]

    return {
        "faithfulness": _col("faithfulness"),
        "answer_relevancy": _col("answer_relevancy"),
        "context_recall": _col("context_recall"),
        "context_precision": _col("context_precision"),
    }


def _mean(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def _fmt(v: float | None) -> str:
    if v is None:
        return "[dim]N/A[/dim]"
    color = "green" if v >= 0.7 else "yellow" if v >= 0.4 else "red"
    return f"[{color}]{v:.2f}[/{color}]"


# ── Collection naming ────────────────────────────────────────────────────────

def _chunk_size_collection(strategy: str, chunk_size: int) -> str:
    """Qdrant collection name for a (strategy, chunk_size) combination."""
    return f"regulatory_docs_{strategy}_cs{chunk_size}"


# ── Overlap proportional to chunk size ───────────────────────────────────────

def _proportional_overlap(chunk_size: int) -> int:
    """~19 % of chunk_size, clamped to [40, 300]."""
    return max(40, min(300, int(chunk_size * 0.19)))


# ── Per-strategy eval ─────────────────────────────────────────────────────────

def _eval_strategy(
    strategy: str,
    questions: list[dict[str, Any]],
    ragas_llm: Any,
    ragas_embeddings: Any,
    dry_run: bool,
    console: Any,
) -> dict[str, Any]:
    from app.llm import generate_answer, is_api_key_available
    from app.search import search

    collection = STRATEGY_COLLECTIONS[strategy]
    api_ok = is_api_key_available()
    records: list[dict[str, Any]] = []
    hits = 0
    n_with_expected = 0

    for i, q in enumerate(questions, 1):
        question = q["question"]
        expected: list[str] = q.get("expected_sources", [])
        ground_truth: str = q.get("ground_truth", "")

        t0 = time.perf_counter()
        results = search(question, top_k=cfg.default_top_k, score_threshold=cfg.score_threshold, collection_name=collection)
        top_score = results[0].score if results else 0.0
        raw_contexts = [r.text for r in results]
        retrieved_sources = [r.source for r in results]

        hit = _retrieval_hit(retrieved_sources, expected)
        if hit is not None:
            n_with_expected += 1
            if hit:
                hits += 1

        answer = ""
        if not dry_run and api_ok and raw_contexts:
            try:
                context_blocks = [f"[{j}] {ctx}" for j, ctx in enumerate(raw_contexts, 1)]
                answer = generate_answer(question, context_blocks)
            except Exception as exc:
                answer = f"[Error: {exc}]"

        latency_ms = int((time.perf_counter() - t0) * 1000)

        if not dry_run:
            records.append({
                "question": question,
                "answer": answer,
                "contexts": raw_contexts,
                "reference": ground_truth,
                "retrieved_sources": retrieved_sources,
                "expected_sources": expected,
                "top_score": round(top_score, 4),
                "retrieval_hit": hit,
                "latency_ms": latency_ms,
            })

    hit_rate = round(hits / n_with_expected, 4) if n_with_expected else None
    avg_top_score = round(sum(r["top_score"] for r in records) / len(records), 4) if records else None
    avg_latency = round(sum(r["latency_ms"] for r in records) / len(records), 1) if records else None

    ragas_scores: dict[str, float | None] = {}
    if not dry_run and ragas_llm and records:
        batch_scores = _run_ragas_batch(records, ragas_llm, ragas_embeddings, console)
        if batch_scores:
            ragas_scores = {k: _mean(v) for k, v in batch_scores.items()}
            for i, rec in enumerate(records):
                rec["faithfulness"] = batch_scores["faithfulness"][i]
                rec["answer_relevancy"] = batch_scores["answer_relevancy"][i]
                rec["context_recall"] = batch_scores["context_recall"][i]
                rec["context_precision"] = batch_scores["context_precision"][i]

    return {
        "strategy": strategy,
        "collection": collection,
        "n_questions": len(questions),
        "hit_rate": hit_rate,
        "avg_top_score": avg_top_score,
        "avg_latency_ms": avg_latency,
        "ragas": ragas_scores,
        "description": STRATEGY_DESCRIPTIONS[strategy],
        "per_question": records,
    }


# ── Results display ───────────────────────────────────────────────────────────

def _display_comparison(results: list[dict[str, Any]], console: Any) -> None:
    from rich.table import Table

    has_ragas = any(r.get("ragas") for r in results)

    table = Table(
        title="Chunking Strategy Comparison  (all other params held constant)",
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Strategy", style="cyan", ratio=2)
    table.add_column("Chunks", justify="right", ratio=1)
    table.add_column("Hit Rate", justify="right", ratio=1)
    table.add_column("Avg Score", justify="right", ratio=1)
    table.add_column("Avg ms", justify="right", ratio=1)
    if has_ragas:
        table.add_column("Faithfulness", justify="right", ratio=1)
        table.add_column("Ans. Rel.", justify="right", ratio=1)
        table.add_column("Ctx. Recall", justify="right", ratio=1)
        table.add_column("Ctx. Prec.", justify="right", ratio=1)

    for r in results:
        rag = r.get("ragas", {})
        n_chunks = r.get("chunk_count", "—")
        hr = r["hit_rate"]
        hr_str = f"{hr:.0%}" if hr is not None else "[dim]N/A[/dim]"

        row = [
            r["strategy"],
            str(n_chunks),
            hr_str,
            f"{r['avg_top_score']:.3f}" if r.get("avg_top_score") is not None else "[dim]N/A[/dim]",
            f"{r['avg_latency_ms']:.0f}" if r.get("avg_latency_ms") is not None else "[dim]N/A[/dim]",
        ]
        if has_ragas:
            row += [
                _fmt(rag.get("faithfulness")),
                _fmt(rag.get("answer_relevancy")),
                _fmt(rag.get("context_recall")),
                _fmt(rag.get("context_precision")),
            ]
        table.add_row(*row)

    console.print(table)
    console.print()

    # Per-strategy explanation
    console.print("[bold]Why results differ:[/bold]")
    for r in results:
        console.print(
            f"\n  [bold cyan]{r['strategy']}[/bold cyan] — "
            f"{STRATEGY_DESCRIPTIONS[r['strategy']]}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def run_chunking_eval(
    questions_path: Path = DEFAULT_QUESTIONS,
    output_path: Path = DEFAULT_OUTPUT,
    reindex: bool = True,
    dry_run: bool = False,
    limit: int | None = None,
    strategies: list[str] | None = None,
) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from app.ingest import run_ingest
    from app.llm import is_api_key_available
    from app.vector_store import get_collection_info

    console = Console()
    strategies = strategies or CHUNKING_STRATEGIES
    questions = _load_questions(questions_path)
    if limit:
        questions = questions[:limit]

    console.print(
        Panel(
            f"[bold green]Chunking Strategy Comparison[/bold green]\n"
            f"Strategies: [cyan]{', '.join(strategies)}[/cyan]\n"
            f"Questions:  [cyan]{len(questions)}[/cyan]   "
            f"chunk_size={cfg.chunk_size}  overlap={cfg.chunk_overlap}  "
            f"top_k={cfg.default_top_k}  threshold={cfg.score_threshold}\n"
            f"Re-index: {'[yellow]yes[/yellow]' if reindex else '[dim]no[/dim]'}   "
            f"Dry run: {'[yellow]yes[/yellow]' if dry_run else '[dim]no[/dim]'}\n"
            f"[dim]Only the chunking strategy varies — everything else is held constant.[/dim]",
            title="InsightPDF",
            expand=False,
        )
    )
    console.print()

    # ── Step 1: Ingest each strategy into its own collection ──────────────────
    chunk_counts: dict[str, int] = {}

    if reindex:
        console.rule("[bold blue]Step 1/3: Ingesting with each strategy[/bold blue]")
        for strat in strategies:
            col = STRATEGY_COLLECTIONS[strat]
            console.print(f"\n  [cyan]{strat}[/cyan] → collection [dim]{col}[/dim]")
            with console.status(f"Ingesting ({strat})…"):
                summary = run_ingest(rebuild=True, strategy=strat, collection_name=col)
            chunk_counts[strat] = summary["chunks"]
            console.print(
                f"  [green]✓[/green] {summary['chunks']} chunks from "
                f"{summary['pages']} pages ({summary['pdfs']} PDFs)"
            )
    else:
        console.print("[dim]Skipping ingestion — using existing collections.[/dim]")
        for strat in strategies:
            col = STRATEGY_COLLECTIONS[strat]
            try:
                info = get_collection_info(col)
                chunk_counts[strat] = info.get("total_points", 0)
            except Exception:
                chunk_counts[strat] = 0

    # ── Step 2: RAGAS setup ───────────────────────────────────────────────────
    console.rule("[bold blue]Step 2/3: Setting up RAGAS judge[/bold blue]")
    ragas_llm = ragas_embeddings = None
    if not dry_run and is_api_key_available():
        ragas_llm, ragas_embeddings = _build_ragas_components(console)
    else:
        console.print("[dim]RAGAS skipped (dry-run or no API key).[/dim]")

    # ── Step 3: Evaluate each strategy ───────────────────────────────────────
    console.rule("[bold blue]Step 3/3: Evaluating strategies[/bold blue]")
    all_results: list[dict[str, Any]] = []

    for strat in strategies:
        console.print(f"\n[bold]Strategy: {strat}[/bold]")
        result = _eval_strategy(strat, questions, ragas_llm, ragas_embeddings, dry_run, console)
        result["chunk_count"] = chunk_counts.get(strat, 0)
        all_results.append(result)

    # ── Display ───────────────────────────────────────────────────────────────
    console.rule("[bold magenta]Results[/bold magenta]")
    _display_comparison(all_results, console)

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "embedding_model": cfg.embedding_model,
            "llm_model": cfg.llm_model,
            "top_k": cfg.default_top_k,
            "score_threshold": cfg.score_threshold,
        },
        "strategies": all_results,
    }
    with open(output_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    console.print(f"[dim]Results saved → {output_path}[/dim]")


# ── Chunk-size sweep ─────────────────────────────────────────────────────────

def _eval_chunk_size(
    strategy: str,
    chunk_size: int,
    overlap: int,
    questions: list[dict[str, Any]],
    ragas_llm: Any,
    ragas_embeddings: Any,
    dry_run: bool,
    console: Any,
) -> dict[str, Any]:
    """Evaluate a single (strategy, chunk_size) configuration."""
    from app.llm import generate_answer, is_api_key_available
    from app.search import search

    collection = _chunk_size_collection(strategy, chunk_size)
    api_ok = is_api_key_available()
    records: list[dict[str, Any]] = []
    hits = 0
    n_with_expected = 0

    for i, q in enumerate(questions, 1):
        question = q["question"]
        expected: list[str] = q.get("expected_sources", [])
        ground_truth: str = q.get("ground_truth", "")

        t0 = time.perf_counter()
        results = search(question, top_k=cfg.default_top_k, score_threshold=cfg.score_threshold, collection_name=collection)
        top_score = results[0].score if results else 0.0
        raw_contexts = [r.text for r in results]
        retrieved_sources = [r.source for r in results]

        hit = _retrieval_hit(retrieved_sources, expected)
        if hit is not None:
            n_with_expected += 1
            if hit:
                hits += 1

        answer = ""
        if not dry_run and api_ok and raw_contexts:
            try:
                context_blocks = [f"[{j}] {ctx}" for j, ctx in enumerate(raw_contexts, 1)]
                answer = generate_answer(question, context_blocks)
            except Exception as exc:
                answer = f"[Error: {exc}]"

        latency_ms = int((time.perf_counter() - t0) * 1000)

        if not dry_run:
            records.append({
                "question": question,
                "answer": answer,
                "contexts": raw_contexts,
                "reference": ground_truth,
                "retrieved_sources": retrieved_sources,
                "expected_sources": expected,
                "top_score": round(top_score, 4),
                "retrieval_hit": hit,
                "latency_ms": latency_ms,
            })

    hit_rate = round(hits / n_with_expected, 4) if n_with_expected else None
    avg_top_score = round(sum(r["top_score"] for r in records) / len(records), 4) if records else None
    avg_latency = round(sum(r["latency_ms"] for r in records) / len(records), 1) if records else None

    ragas_scores: dict[str, float | None] = {}
    if not dry_run and ragas_llm and records:
        batch_scores = _run_ragas_batch(records, ragas_llm, ragas_embeddings, console)
        if batch_scores:
            ragas_scores = {k: _mean(v) for k, v in batch_scores.items()}
            for i, rec in enumerate(records):
                rec["faithfulness"] = batch_scores["faithfulness"][i]
                rec["answer_relevancy"] = batch_scores["answer_relevancy"][i]
                rec["context_recall"] = batch_scores["context_recall"][i]
                rec["context_precision"] = batch_scores["context_precision"][i]

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "collection": collection,
        "n_questions": len(questions),
        "hit_rate": hit_rate,
        "avg_top_score": avg_top_score,
        "avg_latency_ms": avg_latency,
        "ragas": ragas_scores,
        "per_question": records,
    }


def _display_chunk_size_comparison(results: list[dict[str, Any]], console: Any) -> None:
    """Pretty-print chunk-size sweep results in a rich table."""
    from rich.table import Table

    has_ragas = any(r.get("ragas") for r in results)

    table = Table(
        title="Chunk Size Comparison  (strategy + search params held constant)",
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Chunk Size", style="cyan", justify="right", ratio=1)
    table.add_column("Overlap", justify="right", ratio=1)
    table.add_column("Chunks", justify="right", ratio=1)
    table.add_column("Hit Rate", justify="right", ratio=1)
    table.add_column("Avg Score", justify="right", ratio=1)
    table.add_column("Avg ms", justify="right", ratio=1)
    if has_ragas:
        table.add_column("Faithfulness", justify="right", ratio=1)
        table.add_column("Ans. Rel.", justify="right", ratio=1)
        table.add_column("Ctx. Recall", justify="right", ratio=1)
        table.add_column("Ctx. Prec.", justify="right", ratio=1)

    for r in results:
        rag = r.get("ragas", {})
        n_chunks = r.get("chunk_count", "—")
        hr = r["hit_rate"]
        hr_str = f"{hr:.0%}" if hr is not None else "[dim]N/A[/dim]"

        row = [
            str(r["chunk_size"]),
            str(r["chunk_overlap"]),
            str(n_chunks),
            hr_str,
            f"{r['avg_top_score']:.3f}" if r.get("avg_top_score") is not None else "[dim]N/A[/dim]",
            f"{r['avg_latency_ms']:.0f}" if r.get("avg_latency_ms") is not None else "[dim]N/A[/dim]",
        ]
        if has_ragas:
            row += [
                _fmt(rag.get("faithfulness")),
                _fmt(rag.get("answer_relevancy")),
                _fmt(rag.get("context_recall")),
                _fmt(rag.get("context_precision")),
            ]
        table.add_row(*row)

    console.print(table)
    console.print()

    # Explanation of results
    console.print("[bold]How chunk size affects retrieval quality:[/bold]")
    console.print(
        "\n  [bold cyan]Small chunks (200–400)[/bold cyan] — Higher granularity, "
        "more chunks to search. Individual chunks carry less context, which can "
        "hurt faithfulness when the LLM lacks surrounding information to produce "
        "a grounded answer. However, retrieval precision can improve because "
        "each chunk focuses on a narrow topic."
    )
    console.print(
        "\n  [bold cyan]Medium chunks (800)[/bold cyan] — Balanced trade-off. "
        "Enough context per chunk for coherent answers, while still keeping "
        "chunks focused enough for precise retrieval."
    )
    console.print(
        "\n  [bold cyan]Large chunks (1200–2000)[/bold cyan] — Fewer, richer "
        "chunks. Each chunk carries more context, which can improve faithfulness, "
        "but retrieval may become noisier as chunks span multiple topics. "
        "Embedding quality can degrade for very long texts."
    )


def run_chunk_size_eval(
    questions_path: Path = DEFAULT_QUESTIONS,
    output_path: Path = DEFAULT_CHUNK_SIZE_OUTPUT,
    chunk_sizes: list[int] | None = None,
    strategy: str = "paragraph",
    reindex: bool = True,
    dry_run: bool = False,
    limit: int | None = None,
) -> None:
    """Sweep over chunk sizes, keeping the chunking strategy constant.

    For each chunk_size the corpus is re-ingested into a dedicated collection,
    then evaluated with the same questions.  Results are saved to
    eval/chunk_size_comparison.json.
    """
    from rich.console import Console
    from rich.panel import Panel
    from app.ingest import run_ingest
    from app.llm import is_api_key_available
    from app.vector_store import get_collection_info

    console = Console()
    sizes = chunk_sizes or DEFAULT_CHUNK_SIZES
    questions = _load_questions(questions_path)
    if limit:
        questions = questions[:limit]

    overlaps = {sz: _proportional_overlap(sz) for sz in sizes}

    console.print(
        Panel(
            f"[bold green]Chunk Size Sweep[/bold green]\n"
            f"Strategy: [cyan]{strategy}[/cyan]   "
            f"Chunk sizes: [cyan]{', '.join(str(s) for s in sizes)}[/cyan]\n"
            f"Questions:  [cyan]{len(questions)}[/cyan]   "
            f"top_k={cfg.default_top_k}  threshold={cfg.score_threshold}\n"
            f"Re-index: {'[yellow]yes[/yellow]' if reindex else '[dim]no[/dim]'}   "
            f"Dry run: {'[yellow]yes[/yellow]' if dry_run else '[dim]no[/dim]'}\n"
            f"[dim]Only the chunk_size varies — strategy and search params are held constant.[/dim]",
            title="InsightPDF",
            expand=False,
        )
    )
    console.print()

    # ── Step 1: Ingest each chunk size into its own collection ───────────────
    chunk_counts: dict[int, int] = {}

    if reindex:
        console.rule("[bold blue]Step 1/3: Ingesting with each chunk size[/bold blue]")
        for sz in sizes:
            ovlp = overlaps[sz]
            col = _chunk_size_collection(strategy, sz)
            console.print(f"\n  [cyan]chunk_size={sz}  overlap={ovlp}[/cyan] → collection [dim]{col}[/dim]")
            with console.status(f"Ingesting (chunk_size={sz})…"):
                summary = run_ingest(
                    rebuild=True,
                    strategy=strategy,
                    collection_name=col,
                    chunk_size=sz,
                    chunk_overlap=ovlp,
                )
            chunk_counts[sz] = summary["chunks"]
            console.print(
                f"  [green]✓[/green] {summary['chunks']} chunks from "
                f"{summary['pages']} pages ({summary['pdfs']} PDFs)"
            )
    else:
        console.print("[dim]Skipping ingestion — using existing collections.[/dim]")
        for sz in sizes:
            col = _chunk_size_collection(strategy, sz)
            try:
                info = get_collection_info(col)
                chunk_counts[sz] = info.get("total_points", 0)
            except Exception:
                chunk_counts[sz] = 0

    # ── Step 2: RAGAS setup ──────────────────────────────────────────────────
    console.rule("[bold blue]Step 2/3: Setting up RAGAS judge[/bold blue]")
    ragas_llm = ragas_embeddings = None
    if not dry_run and is_api_key_available():
        ragas_llm, ragas_embeddings = _build_ragas_components(console)
    else:
        console.print("[dim]RAGAS skipped (dry-run or no API key).[/dim]")

    # ── Step 3: Evaluate each chunk size ─────────────────────────────────────
    console.rule("[bold blue]Step 3/3: Evaluating chunk sizes[/bold blue]")
    all_results: list[dict[str, Any]] = []

    for sz in sizes:
        ovlp = overlaps[sz]
        console.print(f"\n[bold]Chunk size: {sz}  (overlap: {ovlp})[/bold]")
        result = _eval_chunk_size(strategy, sz, ovlp, questions, ragas_llm, ragas_embeddings, dry_run, console)
        result["chunk_count"] = chunk_counts.get(sz, 0)
        all_results.append(result)

    # ── Display ──────────────────────────────────────────────────────────────
    console.rule("[bold magenta]Results[/bold magenta]")
    _display_chunk_size_comparison(all_results, console)

    # ── Save ─────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sweep_type": "chunk_size",
        "strategy": strategy,
        "config": {
            "embedding_model": cfg.embedding_model,
            "llm_model": cfg.llm_model,
            "top_k": cfg.default_top_k,
            "score_threshold": cfg.score_threshold,
        },
        "chunk_sizes": [
            {
                **r,
                "per_question": r.get("per_question", []),
            }
            for r in all_results
        ],
    }
    with open(output_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    console.print(f"[dim]Results saved → {output_path}[/dim]")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Compare chunking strategies with RAGAS metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.chunking_eval                                  # full run (re-index + RAGAS)
  python -m app.chunking_eval --no-reindex                     # skip ingestion
  python -m app.chunking_eval --dry-run                        # retrieval only
  python -m app.chunking_eval --limit 3                        # first 3 questions
  python -m app.chunking_eval --chunk-sizes 200 400 800 1200 2000   # chunk-size sweep
  python -m app.chunking_eval --chunk-sizes 200 800 2000 --dry-run  # quick size sweep
        """,
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-reindex", action="store_true", help="Skip ingestion, use existing collections")
    parser.add_argument("--dry-run", action="store_true", help="Retrieval only — no LLM / RAGAS")
    parser.add_argument("--limit", type=int, default=None, metavar="N")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=CHUNKING_STRATEGIES,
        default=None,
        help="Subset of strategies to compare (default: all three)",
    )
    parser.add_argument(
        "--chunk-sizes",
        nargs="+",
        type=int,
        default=None,
        metavar="SIZE",
        help=(
            "Sweep over multiple chunk sizes (e.g. --chunk-sizes 200 400 800 1200 2000). "
            "Uses a single strategy (default: paragraph) and varies only chunk_size. "
            f"Default sizes when flag is given without values: {DEFAULT_CHUNK_SIZES}"
        ),
    )
    parser.add_argument(
        "--sweep-strategy",
        choices=CHUNKING_STRATEGIES,
        default="paragraph",
        help="Strategy to use for the chunk-size sweep (default: paragraph)",
    )
    args = parser.parse_args()

    if not args.questions.exists():
        print(f"[ERROR] Questions file not found: {args.questions}", file=sys.stderr)
        sys.exit(1)

    # Chunk-size sweep mode
    if args.chunk_sizes is not None:
        sizes = args.chunk_sizes if args.chunk_sizes else DEFAULT_CHUNK_SIZES
        run_chunk_size_eval(
            questions_path=args.questions,
            output_path=args.output or DEFAULT_CHUNK_SIZE_OUTPUT,
            chunk_sizes=sorted(sizes),
            strategy=args.sweep_strategy,
            reindex=not args.no_reindex,
            dry_run=args.dry_run,
            limit=args.limit,
        )
    else:
        # Default: strategy comparison
        run_chunking_eval(
            questions_path=args.questions,
            output_path=args.output or DEFAULT_OUTPUT,
            reindex=not args.no_reindex,
            dry_run=args.dry_run,
            limit=args.limit,
            strategies=args.strategies,
        )
