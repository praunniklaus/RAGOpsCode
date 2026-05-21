"""
RAGAS evaluation harness — runs the EXACT same pipeline as the Streamlit UI
and scores it with four LLM-as-judge metrics.

Every question appends one JSONL record to eval/ragas_results.jsonl.  Each
record carries a run_id (ISO-8601 UTC timestamp) and a config_snapshot so you
can compare how changing chunk_size, score_threshold, or the LLM model affects
retrieval and generation quality over time.

Usage
-----
    python -m app.ragas_eval                        # all 12 questions
    python -m app.ragas_eval --limit 3              # quick sanity check
    python -m app.ragas_eval --simulate-staleness   # poison Q1, watch scores collapse
    python -m app.ragas_eval --dry-run              # retrieval only, no LLM / RAGAS
    python -m app.ragas_eval --output path/to/out.jsonl

Output record schema
--------------------
{
  "run_id":         "2025-05-19T12:34:56Z",   # UTC timestamp, same for all rows in a run
  "config_snapshot": {                         # pipeline settings at eval time
    "chunk_size": 800, "chunk_overlap": 150,
    "min_page_chars": 100, "min_chunk_chars": 80,
    "embedding_model": "...", "score_threshold": 0.20,
    "top_k": 5, "llm_provider": "openai", "llm_model": "gpt-4o-mini"
  },
  "simulated_staleness": false,
  "question": "...",
  "answer": "...",
  "contexts": ["...", "..."],
  "reference": "...",              # ground_truth from questions.jsonl (for recall/precision)
  "retrieved_sources": ["a.pdf"],
  "expected_sources": ["a.pdf"],
  "top_score": 0.6234,
  "retrieval_hit": true,
  "latency_ms": 1240,
  "faithfulness": 0.92,           # null when RAGAS skipped (dry-run / no key)
  "answer_relevancy": 0.87,
  "context_recall": 0.75,         # null when no ground_truth available
  "context_precision": 0.80
}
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
from app.llm import generate_answer, is_api_key_available
from app.rag import answer_question, format_context_for_prompt
from app.search import search

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
DEFAULT_OUTPUT = Path("eval/ragas_results.jsonl")

# Injected when --simulate-staleness is used on the first question.
# Demonstrates that RAGAS metrics correctly detect irrelevant context.
STALE_CONTEXT = [
    "The powerhouse of the cell is the mitochondria. "
    "The weather today is sunny with a high chance of rain near coastal areas. "
    "Ancient Rome was founded in 753 BC according to Roman mythology."
]


# ── Config snapshot ───────────────────────────────────────────────────────────

def _config_snapshot() -> dict[str, Any]:
    """Captures the pipeline configuration at eval time for reproducibility."""
    return {
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "min_page_chars": cfg.min_page_chars,
        "min_chunk_chars": cfg.min_chunk_chars,
        "embedding_model": cfg.embedding_model,
        "score_threshold": cfg.score_threshold,
        "top_k": cfg.default_top_k,
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
    }


# ── Data loading ──────────────────────────────────────────────────────────────

def load_questions(path: Path) -> list[dict[str, Any]]:
    """Parses a JSONL file into a list of question dicts."""
    questions: list[dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


from app.eval_utils import retrieval_hit as _retrieval_hit, AppEmbeddingsAdapter as _AppEmbeddingsAdapter


# ── RAGAS setup ───────────────────────────────────────────────────────────────

def _build_ragas_components(console: Any) -> tuple[Any, Any] | tuple[None, None]:
    """Creates RAGAS LLM + embeddings wrappers using the configured provider.

    RAGAS 0.4 requires the old-style Metric singletons (faithfulness, etc.) with
    .llm/.embeddings set via LangchainLLMWrapper.  The RAGAS judge uses the same
    model as the generation pipeline (cfg.llm_model / cfg.llm_provider).
    """
    provider = cfg.llm_provider.lower()

    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except ImportError as exc:
        console.print(f"[yellow]RAGAS not installed: {exc}[/yellow]")
        return None, None

    # Build LangChain LLM matching the configured provider
    if provider == "openai":
        api_key = cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS judge skipped — OPENAI_API_KEY not set in .env.[/yellow]"
            )
            return None, None
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            console.print("[yellow]langchain-openai not installed.[/yellow]")
            return None, None
        lc_llm = ChatOpenAI(model=cfg.llm_model, api_key=api_key, temperature=0)

    elif provider == "anthropic":
        api_key = cfg.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS judge skipped — ANTHROPIC_API_KEY not set in .env.[/yellow]"
            )
            return None, None
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            console.print(
                "[yellow]langchain-anthropic not installed — "
                "run: pip install langchain-anthropic[/yellow]"
            )
            return None, None
        lc_llm = ChatAnthropic(model=cfg.llm_model, api_key=api_key, temperature=0)  # type: ignore[call-arg]

    elif provider == "gemini":
        api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            console.print(
                "[yellow]RAGAS judge skipped — GEMINI_API_KEY not set in .env.[/yellow]"
            )
            return None, None
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            console.print(
                "[yellow]langchain-google-genai not installed — "
                "run: pip install langchain-google-genai[/yellow]"
            )
            return None, None
        lc_llm = ChatGoogleGenerativeAI(
            model=cfg.llm_model,
            google_api_key=api_key,
            temperature=0,
            request_timeout=120,  # Gemini free tier is slow; default 10s causes TimeoutErrors
            max_retries=5,
        )

    else:
        console.print(
            f"[yellow]RAGAS judge skipped — unknown provider '{cfg.llm_provider}'.[/yellow]"
        )
        return None, None

    ragas_llm = LangchainLLMWrapper(lc_llm)

    # Embeddings: reuse the singleton already loaded by the retrieval pipeline
    ragas_embeddings = LangchainEmbeddingsWrapper(_AppEmbeddingsAdapter())

    return ragas_llm, ragas_embeddings


def _run_ragas(
    records: list[dict[str, Any]],
    ragas_llm: Any,
    ragas_embeddings: Any,
    console: Any,
) -> dict[str, list[float | None]] | None:
    """Runs RAGAS over all records and returns per-question metric scores.

    Returns a dict mapping metric name → list of float|None (one entry per record).
    Uses the old-style singleton metric instances required by ragas.evaluate() 0.4.x.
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
    except ImportError as exc:
        console.print(f"[bold red]RAGAS import error: {exc}[/bold red]")
        return None

    has_reference = any(r.get("reference") for r in records)

    # Wire the judge LLM/embeddings onto the singleton metric objects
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

    with console.status("[bold cyan]RAGAS: LLM-as-judge scoring all questions…[/bold cyan]"):
        try:
            result = evaluate(
                dataset=dataset,
                metrics=metrics,
                raise_exceptions=False,
                show_progress=False,
            )
            df = result.to_pandas()
        except Exception as exc:
            console.print(f"[bold red]RAGAS evaluation failed: {exc}[/bold red]")
            return None

    # Extract per-row scores into plain lists so they can be serialised to JSON
    def _col(name: str) -> list[float | None]:
        if name not in df.columns:
            return [None] * len(records)
        return [
            None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
            for v in df[name]
        ]

    return {
        "faithfulness": _col("faithfulness"),
        "answer_relevancy": _col("answer_relevancy"),
        "context_recall": _col("context_recall"),
        "context_precision": _col("context_precision"),
    }


# ── Rich display helpers ──────────────────────────────────────────────────────

def _fmt(v: float | None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "[dim]N/A[/dim]"
    color = "green" if v >= 0.7 else "yellow" if v >= 0.4 else "red"
    return f"[{color}]{v:.2f}[/{color}]"


def _display_per_question_table(
    records: list[dict[str, Any]],
    scores: dict[str, list[float | None]] | None,
    has_reference: bool,
    console: Any,
) -> None:
    from rich.table import Table

    table = Table(
        title="RAGAS Results — per question",
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Question", style="cyan", ratio=4)
    table.add_column("Faith.", justify="right", ratio=1)
    table.add_column("Ans. Rel.", justify="right", ratio=1)
    if has_reference:
        table.add_column("Ctx. Recall", justify="right", ratio=1)
        table.add_column("Ctx. Prec.", justify="right", ratio=1)
    table.add_column("Score", justify="right", ratio=1)
    table.add_column("Hit", justify="center", ratio=1)

    for i, rec in enumerate(records):
        q = rec["question"]
        q_short = q[:52] + "…" if len(q) > 52 else q
        hit = rec.get("retrieval_hit")
        hit_str = "✅" if hit is True else ("❌" if hit is False else "[dim]—[/dim]")
        top_score = rec.get("top_score", 0.0)

        if scores:
            faith = scores["faithfulness"][i]
            rel = scores["answer_relevancy"][i]
            recall = scores["context_recall"][i]
            prec = scores["context_precision"][i]
        else:
            faith = rel = recall = prec = None

        cells = [q_short, _fmt(faith), _fmt(rel)]
        if has_reference:
            cells += [_fmt(recall), _fmt(prec)]
        cells += [f"{top_score:.3f}", hit_str]
        table.add_row(*cells)

    console.print(table)


def _display_aggregate(
    records: list[dict[str, Any]],
    scores: dict[str, list[float | None]] | None,
    hits: int,
    n_with_expected: int,
    console: Any,
) -> None:
    from rich.table import Table

    table = Table(title="Aggregate", header_style="bold blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    n = len(records)
    table.add_row("Questions evaluated", str(n))

    if n_with_expected:
        table.add_row(
            "Retrieval hit rate",
            f"{hits / n_with_expected:.1%}  ({hits}/{n_with_expected})",
        )

    avg_score = sum(r.get("top_score", 0) for r in records) / n if n else 0
    table.add_row("Avg top retrieval score", f"{avg_score:.4f}")

    avg_lat = sum(r.get("latency_ms", 0) for r in records) / n if n else 0
    table.add_row("Avg latency", f"{avg_lat:.0f} ms")

    if scores:
        for key, label in [
            ("faithfulness", "RAGAS Faithfulness"),
            ("answer_relevancy", "RAGAS Answer Relevancy"),
            ("context_recall", "RAGAS Context Recall"),
            ("context_precision", "RAGAS Context Precision"),
        ]:
            vals = [v for v in scores[key] if v is not None]
            if vals:
                mean = sum(vals) / len(vals)
                table.add_row(label, _fmt(mean))

    console.print(table)


# ── Main evaluation function ──────────────────────────────────────────────────

def run_ragas_eval(
    questions_path: Path = DEFAULT_QUESTIONS,
    output_path: Path = DEFAULT_OUTPUT,
    simulate_staleness: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
) -> None:
    from rich.console import Console
    from rich.panel import Panel

    console = Console()

    # ── Load questions ────────────────────────────────────────────────────────
    questions = load_questions(questions_path)
    if limit:
        questions = questions[:limit]
    if not questions:
        console.print("[bold red]No questions found in questions file. Aborting.[/bold red]")
        sys.exit(1)

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshot = _config_snapshot()
    api_ok = is_api_key_available()

    # ── Banner ────────────────────────────────────────────────────────────────
    lines = [
        "[bold green]InsightPDF RAGAS Evaluation[/bold green]",
        f"Run ID  : [cyan]{run_id}[/cyan]",
        f"Provider: [cyan]{cfg.llm_provider}[/cyan] / [cyan]{cfg.llm_model}[/cyan]   "
        f"Questions: [cyan]{len(questions)}[/cyan]   "
        f"Threshold: [cyan]{cfg.score_threshold}[/cyan]   "
        f"Top-K: [cyan]{cfg.default_top_k}[/cyan]",
        f"Staleness: {'[bold yellow]ON — Q1 context will be poisoned[/bold yellow]' if simulate_staleness else '[dim]off[/dim]'}   "
        f"Dry run: {'[bold yellow]ON[/bold yellow]' if dry_run else '[dim]off[/dim]'}",
        f"Output  : [dim]{output_path}[/dim]",
    ]
    console.print(Panel("\n".join(lines), title="InsightPDF Eval", expand=False))
    console.print()

    # ── RAGAS judge setup ─────────────────────────────────────────────────────
    ragas_llm = ragas_embeddings = None
    if not dry_run and api_ok:
        ragas_llm, ragas_embeddings = _build_ragas_components(console)

    # ── Per-question loop ─────────────────────────────────────────────────────
    records: list[dict[str, Any]] = []
    hits = 0
    n_with_expected = 0

    for i, q in enumerate(questions, 1):
        question: str = q["question"]
        expected_sources: list[str] = q.get("expected_sources", [])
        ground_truth: str = q.get("ground_truth", "")
        is_stale = simulate_staleness and i == 1

        console.rule(f"[bold blue]{i}/{len(questions)}[/bold blue]")
        console.print(f"[bold]{question}[/bold]")
        if is_stale:
            console.print(
                "  [bold yellow]⚠ STALENESS SIMULATION[/bold yellow] — "
                "retrieved context will be replaced with irrelevant text"
            )

        t0 = time.perf_counter()

        if is_stale:
            # Staleness path: retrieve normally for source tracking, but replace
            # the context fed to the LLM and RAGAS with irrelevant text.
            raw_results = search(question, top_k=cfg.default_top_k, score_threshold=cfg.score_threshold)
            retrieved_sources = [r.source for r in raw_results]
            top_score = raw_results[0].score if raw_results else 0.0
            raw_contexts = STALE_CONTEXT

            answer = ""
            if not dry_run and api_ok:
                stale_blocks = [f"[{j}] {ctx}" for j, ctx in enumerate(raw_contexts, 1)]
                try:
                    answer = generate_answer(question, stale_blocks)
                except Exception as exc:
                    console.print(f"  [red]Generation failed: {exc}[/red]")
                    answer = f"[Error: {exc}]"
        else:
            # Normal path: answer_question() runs the EXACT same pipeline as the UI.
            if not dry_run and api_ok:
                try:
                    rag_result = answer_question(
                        question,
                        top_k=cfg.default_top_k,
                        score_threshold=cfg.score_threshold,
                    )
                    answer = rag_result.answer
                    retrieved_sources = [r.source for r in rag_result.contexts]
                    top_score = rag_result.contexts[0].score if rag_result.contexts else 0.0
                    raw_contexts = [r.text for r in rag_result.contexts]
                except Exception as exc:
                    console.print(f"  [red]answer_question() failed: {exc}[/red]")
                    answer = f"[Error: {exc}]"
                    retrieved_sources, top_score, raw_contexts = [], 0.0, []
            else:
                # Dry-run or no key: retrieval only
                raw_results = search(
                    question, top_k=cfg.default_top_k, score_threshold=cfg.score_threshold
                )
                retrieved_sources = [r.source for r in raw_results]
                top_score = raw_results[0].score if raw_results else 0.0
                raw_contexts = [r.text for r in raw_results]
                answer = ""

        latency_ms = int((time.perf_counter() - t0) * 1000)

        # ── Console preview ───────────────────────────────────────────────────
        console.print(
            f"  [cyan]Retrieved {len(raw_contexts)} chunks[/cyan]  "
            f"top score: [cyan]{top_score:.4f}[/cyan]  "
            f"latency: [cyan]{latency_ms} ms[/cyan]"
        )
        for j, ctx in enumerate(raw_contexts[:2], 1):
            snippet = ctx[:100] + "…" if len(ctx) > 100 else ctx
            console.print(f"  [dim]{j}. {snippet}[/dim]")
        if answer and not dry_run:
            console.print(
                f"  [magenta]Answer:[/magenta] "
                f"{answer[:120]}{'…' if len(answer) > 120 else ''}"
            )

        # ── Retrieval hit tracking ────────────────────────────────────────────
        hit = _retrieval_hit(retrieved_sources, expected_sources)
        if hit is not None:
            n_with_expected += 1
            if hit:
                hits += 1
        hit_label = "✅" if hit is True else ("❌" if hit is False else "—")
        console.print(f"  [dim]Retrieval hit: {hit_label}[/dim]")
        console.print()

        if dry_run:
            continue

        records.append({
            "run_id": run_id,
            "config_snapshot": snapshot,
            "simulated_staleness": is_stale,
            "question": question,
            "answer": answer,
            "contexts": raw_contexts,
            "reference": ground_truth,
            "retrieved_sources": retrieved_sources,
            "expected_sources": expected_sources,
            "top_score": round(top_score, 4),
            "retrieval_hit": hit,
            "latency_ms": latency_ms,
            # RAGAS scores filled in below after batch evaluation
            "faithfulness": None,
            "answer_relevancy": None,
            "context_recall": None,
            "context_precision": None,
        })

    if dry_run:
        console.print()
        console.print(Panel(
            f"[bold green]Dry run complete[/bold green] — "
            f"{len(questions)} questions retrieved, no LLM calls made.",
            expand=False,
        ))
        return

    if not records:
        console.print("[red]No records collected — nothing to evaluate.[/red]")
        return

    # ── RAGAS batch evaluation ────────────────────────────────────────────────
    console.rule("[bold magenta]RAGAS Evaluation[/bold magenta]")
    scores: dict[str, list[float | None]] | None = None

    if ragas_llm:
        scores = _run_ragas(records, ragas_llm, ragas_embeddings, console)
        if scores:
            # Merge per-question scores back into records
            for i, rec in enumerate(records):
                rec["faithfulness"] = scores["faithfulness"][i]
                rec["answer_relevancy"] = scores["answer_relevancy"][i]
                rec["context_recall"] = scores["context_recall"][i]
                rec["context_precision"] = scores["context_precision"][i]
    else:
        console.print("[dim]RAGAS judge not available — metric scores will be null.[/dim]")

    # ── Display results ───────────────────────────────────────────────────────
    console.rule("[bold blue]Results[/bold blue]")
    has_reference = any(r.get("reference") for r in records)

    _display_per_question_table(records, scores, has_reference, console)
    console.print()
    _display_aggregate(records, scores, hits, n_with_expected, console)

    # ── Persist results (append to JSONL — each run adds new lines) ───────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    console.print(
        f"\n[dim]{len(records)} records appended → {output_path}[/dim]"
    )
    console.print(
        f"[dim]Run ID: {run_id}  |  "
        f"Filter with: grep '{run_id}' {output_path}[/dim]"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline with RAGAS metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.ragas_eval                        # full evaluation
  python -m app.ragas_eval --limit 3              # quick check
  python -m app.ragas_eval --simulate-staleness   # demo metric degradation
  python -m app.ragas_eval --dry-run              # retrieval only
        """,
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS,
        help=f"Path to JSONL questions file (default: {DEFAULT_QUESTIONS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to append JSONL results (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--simulate-staleness",
        action="store_true",
        help="Replace Q1 retrieved context with irrelevant text to demonstrate metric detection",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run retrieval only — no LLM generation, no RAGAS scoring",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Evaluate only the first N questions",
    )

    args = parser.parse_args()

    if not args.questions.exists():
        print(f"[ERROR] Questions file not found: {args.questions}", file=sys.stderr)
        sys.exit(1)

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    run_ragas_eval(
        questions_path=args.questions,
        output_path=args.output,
        simulate_staleness=args.simulate_staleness,
        dry_run=args.dry_run,
        limit=args.limit,
    )
