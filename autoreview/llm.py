"""Lazy LLM construction.

Nothing here runs at import time, so modules (and tests) can be imported without
GROQ_API_KEY. The model is built on first use.
"""

from __future__ import annotations

import os
from functools import lru_cache

from . import DEFAULT_MODEL


class MissingAPIKeyError(RuntimeError):
    """Raised when an LLM is needed but GROQ_API_KEY is not set."""


def default_model() -> str:
    return os.environ.get("AUTOREVIEW_MODEL") or DEFAULT_MODEL


@lru_cache(maxsize=8)
def _build(model: str, temperature: float):
    from langchain_groq import ChatGroq  # imported lazily: keeps CLI startup and tests light

    return ChatGroq(model=model, temperature=temperature, max_retries=2)


def get_llm(model: str | None = None, temperature: float = 0.0):
    """Return a cached ChatGroq client for `model` (default: AUTOREVIEW_MODEL or openai/gpt-oss-120b)."""
    if not os.environ.get("GROQ_API_KEY"):
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Get a key at https://console.groq.com and export it "
            "(or put it in a .env file)."
        )
    return _build(model or default_model(), temperature)


def message_text(response) -> str:
    """Text content of a chat model response (str, message object, or list of content parts)."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        return "".join(parts)
    return "" if content is None else str(content)
