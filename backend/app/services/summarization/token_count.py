"""Token counting for summarization context budgeting."""

from __future__ import annotations

import functools

import tiktoken


@functools.lru_cache(maxsize=8)
def _encoder_for_openai_model(api_model: str):
    try:
        return tiktoken.encoding_for_model(api_model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens_openai(text: str, api_model: str) -> int:
    enc = _encoder_for_openai_model(api_model)
    return len(enc.encode(text or ""))


def count_tokens_ollama_heuristic(text: str) -> int:
    """Rough token estimate for local models (chars/4), good enough for budgeting."""
    return max(1, len(text or "") // 4) if text else 0
