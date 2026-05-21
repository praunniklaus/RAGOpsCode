"""
LLM provider wrapper for RAG answer generation.

Supports Anthropic and OpenAI. Set LLM_PROVIDER in .env to switch.
Adding a new provider only requires a new _generate_<provider>() function here.
"""

from __future__ import annotations

import logging
import os
from typing import List

from app.config import cfg

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise assistant for regulatory and policy documents. "
    "Answer only from the provided context. "
    "Do not infer requirements that are not stated in the text. "
    "If the context is incomplete, ambiguous, or does not answer the question, say so explicitly. "
    "Do not present legal advice or compliance conclusions beyond the retrieved text. "
    "Cite every material statement inline using [source p.page]."
)

_INSTRUCTIONS = (
    "Instructions:\n"
    "- Give a concise, document-grounded answer.\n"
    "- Prefer direct statements of obligations, permissions, conditions, definitions, and exceptions.\n"
    "- Use bullet points when helpful.\n"
    "- Cite each factual claim using [source p.page].\n"
    "- If multiple chunks disagree, mention the uncertainty.\n"
    "- If the question asks for interpretation beyond the text, say that the documents do not provide enough information for a reliable conclusion.\n"
    "- If the answer is not in the context, say so explicitly."
)


def generate_answer(question: str, context_blocks: List[str]) -> str:
    """Generates a grounded answer using the configured LLM provider.

    Dispatches to _generate_anthropic, _generate_openai, or _generate_gemini based on cfg.llm_provider.
    """
    provider = cfg.llm_provider.lower()
    if provider == "anthropic":
        return _generate_anthropic(question, context_blocks)
    if provider == "openai":
        return _generate_openai(question, context_blocks)
    if provider == "gemini":
        return _generate_gemini(question, context_blocks)
    raise RuntimeError(
        f"Unknown LLM_PROVIDER '{cfg.llm_provider}'. Supported: 'anthropic', 'openai', 'gemini'."
    )



def is_api_key_available() -> bool:
    """Returns True if an API key for the configured provider is present."""
    provider = cfg.llm_provider.lower()
    if provider == "anthropic":
        return bool(cfg.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", ""))
    if provider == "openai":
        return bool(cfg.openai_api_key or os.getenv("OPENAI_API_KEY", ""))
    if provider == "gemini":
        return bool(cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", ""))
    return False



# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _build_user_message(question: str, context_blocks: List[str]) -> str:
    context_str = "\n\n".join(context_blocks)
    return (
        f"Question:\n{question}\n\n"
        f"Retrieved context:\n{context_str}\n\n"
        f"{_INSTRUCTIONS}"
    )


def _generate_anthropic(question: str, context_blocks: List[str]) -> str:
    api_key = cfg.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to .env or export it in your shell."
        )
    try:
        from anthropic import Anthropic
    except ImportError as exc:
        raise RuntimeError("Run: pip install anthropic") from exc

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=cfg.llm_model,
        max_tokens=1024,
        temperature=cfg.temperature,
        system=[
            {
                "type": "text",
                "text": _SYSTEM_PROMPT,
                # Static system prompt is eligible for Anthropic prompt caching.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": _build_user_message(question, context_blocks)}],
    )
    return response.content[0].text


def _generate_openai(question: str, context_blocks: List[str]) -> str:
    api_key = cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env or export it in your shell."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Run: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=cfg.llm_model,
        max_tokens=1024,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_message(question, context_blocks)},
        ],
    )
    return response.choices[0].message.content


def _generate_gemini(question: str, context_blocks: List[str]) -> str:
    import time
    import re as _re

    api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env or export it in your shell."
        )
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError("Run: pip install google-generativeai") from exc

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=cfg.llm_model,
        generation_config={"temperature": cfg.temperature},
        system_instruction=_SYSTEM_PROMPT,
    )
    prompt = _build_user_message(question, context_blocks)

    # Retry up to 3 times on 429 rate-limit errors (Gemini free tier: 5 req/min).
    # Parse the retry_delay from the error message when available; fall back to 30s.
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "quota" in msg.lower() or "rate" in msg.lower()
            if is_rate_limit and attempt < max_attempts:
                # Try to extract retry_delay from the error message (e.g. "retry in 20.13s")
                m = _re.search(r"retry[^\d]*(\d+(?:\.\d+)?)\s*s", msg, _re.IGNORECASE)
                wait = float(m.group(1)) + 2 if m else 30.0
                logger.warning(
                    "Gemini 429 rate limit (attempt %d/%d) — waiting %.0fs before retry",
                    attempt, max_attempts, wait,
                )
                time.sleep(wait)
            else:
                logger.error("Gemini generation failed: %s", exc)
                raise RuntimeError(f"Gemini API error: {exc}") from exc
    raise RuntimeError("Gemini API: max retries exceeded")
