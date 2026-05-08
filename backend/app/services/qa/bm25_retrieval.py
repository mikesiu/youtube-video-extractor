"""BM25-based segment selection for long-transcript Q&A."""

from __future__ import annotations

import re
from collections.abc import Callable

from rank_bm25 import BM25Okapi

from .errors import TranscriptTooLongError
from .qa_messages import build_qa_user_message

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def select_lines_bm25(
    lines: list[str],
    question: str,
    *,
    count_tokens: Callable[[str], int],
    max_user_tokens: int,
    top_n: int,
    neighbor_radius: int,
) -> list[str]:
    """
    Return a chronological subset of ``lines`` that fits ``max_user_tokens``
    for the full QA user message, using BM25 to rank segments.
    """
    if not lines:
        return []

    if max_user_tokens < 32:
        raise TranscriptTooLongError(
            estimated_prompt_tokens=max_user_tokens + 1,
            limit=max_user_tokens,
        )

    tokenized_corpus = [tokenize(line) for line in lines]
    # BM25 requires non-empty docs; use a placeholder for empty token lists
    safe_corpus = [t if t else ["_"] for t in tokenized_corpus]
    bm25 = BM25Okapi(safe_corpus)
    q_tok = tokenize(question)
    if not q_tok:
        ranked_order = list(range(len(lines)))
    else:
        scores = bm25.get_scores(q_tok)
        ranked_order = sorted(
            range(len(lines)),
            key=lambda i: scores[i],
            reverse=True,
        )

    n_take = max(1, min(top_n, len(lines)))
    top_indices = ranked_order[:n_take]

    radius = max(0, neighbor_radius)
    expanded: set[int] = set()
    for i in top_indices:
        for d in range(-radius, radius + 1):
            j = i + d
            if 0 <= j < len(lines):
                expanded.add(j)

    chronological = sorted(expanded)

    picked: list[str] = []
    for idx in chronological:
        candidate = picked + [lines[idx]]
        msg = build_qa_user_message(candidate, question)
        if count_tokens(msg) <= max_user_tokens:
            picked = candidate

    if picked:
        return picked

    # Try the single highest-scoring line, or the first chronological candidate
    for idx in chronological:
        msg = build_qa_user_message([lines[idx]], question)
        if count_tokens(msg) <= max_user_tokens:
            return [lines[idx]]

    raise TranscriptTooLongError(
        estimated_prompt_tokens=count_tokens(build_qa_user_message(lines, question)),
        limit=max_user_tokens,
    )
