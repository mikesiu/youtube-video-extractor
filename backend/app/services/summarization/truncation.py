"""Head/tail truncation of transcript lines to fit an LLM user-message token budget."""

from __future__ import annotations

from collections.abc import Callable

OMITTED_MARKER = (
    "\n\n--- [Middle of transcript omitted due to length — summary may miss "
    "central portions.] ---\n\n"
)


def _count_join(lines: list[str], count_tokens: Callable[[str], int]) -> int:
    if not lines:
        return 0
    return count_tokens("\n".join(lines))


def _largest_prefix_within_budget(
    lines: list[str],
    budget: int,
    count_tokens: Callable[[str], int],
) -> int:
    """Largest i in [0, len(lines)] such that tokens(lines[:i]) <= budget."""
    lo, hi = 0, len(lines)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        c = _count_join(lines[:mid], count_tokens)
        if c <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _smallest_suffix_start_within_budget(
    lines: list[str],
    budget: int,
    count_tokens: Callable[[str], int],
) -> int:
    """Smallest j in [0, len(lines)] such that tokens(lines[j:]) <= budget."""
    lo, hi = 0, len(lines)
    best = len(lines)
    while lo <= hi:
        mid = (lo + hi) // 2
        c = _count_join(lines[mid:], count_tokens)
        if c <= budget:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def build_truncated_user_text(
    lines: list[str],
    *,
    user_token_budget: int,
    count_tokens: Callable[[str], int],
) -> tuple[str, bool]:
    """Return (user_message_text, is_truncated).

    If the full transcript fits in ``user_token_budget``, ``is_truncated`` is False.
    Otherwise head and tail portions are kept with ``OMITTED_MARKER`` between them.
    """
    if user_token_budget <= 0:
        return "", True

    if not lines:
        return "", False

    full = "\n".join(lines)
    if count_tokens(full) <= user_token_budget:
        return full, False

    sep_tok = count_tokens(OMITTED_MARKER)
    inner = user_token_budget - sep_tok
    if inner <= 32:
        # Degenerate: return as much as possible from the start only
        i = _largest_prefix_within_budget(lines, user_token_budget, count_tokens)
        return "\n".join(lines[:i]), True

    head_budget = inner // 2
    tail_budget = inner - head_budget

    i = _largest_prefix_within_budget(lines, head_budget, count_tokens)
    j = _smallest_suffix_start_within_budget(lines, tail_budget, count_tokens)

    if i == 0 and j >= len(lines):
        return "\n".join(lines[:1]), True

    if i < j:
        head_part = "\n".join(lines[:i])
        tail_part = "\n".join(lines[j:])
        return head_part + OMITTED_MARKER + tail_part, True

    # Overlap: fall back to maximal prefix that leaves room for a minimal tail
    # (at least one line at end if possible).
    for tail_keep in range(1, len(lines) + 1):
        j2 = len(lines) - tail_keep
        if j2 <= 0:
            break
        tail_tok = _count_join(lines[j2:], count_tokens)
        if tail_tok > inner:
            continue
        head_allow = inner - tail_tok - sep_tok
        if head_allow < 0:
            continue
        i2 = _largest_prefix_within_budget(lines, head_allow, count_tokens)
        if i2 <= j2:
            return (
                "\n".join(lines[:i2]) + OMITTED_MARKER + "\n".join(lines[j2:]),
                True,
            )

    i3 = _largest_prefix_within_budget(lines, user_token_budget, count_tokens)
    return "\n".join(lines[:i3]), True
