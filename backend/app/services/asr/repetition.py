"""Drop Whisper decoder loops such as one short phrase repeated for many seconds."""

from __future__ import annotations

import re
from typing import Any

_SEPARATORS = re.compile(r"[\s,，.。!！?？、;；:：\"'“”]+")
_MIN_UNIT = 2
_MAX_UNIT = 12
_MIN_REPEATS = 4
_MAX_LEFTOVER_CHARS = 2


def suppress_repetition_loop(text: str) -> str | None:
    """Return cleaned text, or None when the segment is almost only a repeated phrase."""
    stripped = text.strip()
    if not stripped:
        return None
    compact = _SEPARATORS.sub("", stripped)
    loop = _longest_loop(compact)
    if loop is None:
        return stripped
    unit, _count, span = loop
    leftover = len(compact) - span
    if leftover <= _MAX_LEFTOVER_CHARS:
        return None
    return _collapse_run(stripped, unit)


class _RepeatLimitedModel:
    """Forward CTranslate2 calls and add repeat limits to ``generate``.

    ``ctranslate2.models.Whisper.generate`` is a read-only extension method, so
    the limits have to live on a Python stand-in that WhisperX already calls.
    """

    def __init__(
        self,
        inner: Any,
        *,
        no_repeat_ngram_size: int,
        repetition_penalty: float,
    ) -> None:
        self._inner = inner
        self._no_repeat_ngram_size = no_repeat_ngram_size
        self._repetition_penalty = repetition_penalty

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if self._no_repeat_ngram_size > 0:
            kwargs.setdefault("no_repeat_ngram_size", self._no_repeat_ngram_size)
        if self._repetition_penalty != 1:
            kwargs.setdefault("repetition_penalty", self._repetition_penalty)
        return self._inner.generate(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def limit_decode_repetition(
    pipeline: Any,
    no_repeat_ngram_size: int,
    repetition_penalty: float,
) -> None:
    """Pass repeat limits into the batched CTranslate2 generate call.

    WhisperX's batched path reads beam size from its options but does not pass
    ``no_repeat_ngram_size`` or ``repetition_penalty`` on some versions; wrapping
    the inner model keeps those kwargs on ``generate``. Newer WhisperX also
    accepts them via ``asr_options`` — both paths are safe together.
    """
    if no_repeat_ngram_size <= 0 and repetition_penalty == 1:
        return
    holder = pipeline.model
    if isinstance(holder.model, _RepeatLimitedModel):
        return
    holder.model = _RepeatLimitedModel(
        holder.model,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
    )


def _longest_loop(compact: str) -> tuple[str, int, int] | None:
    best: tuple[str, int, int] | None = None
    upper = min(_MAX_UNIT, len(compact) // _MIN_REPEATS)
    for size in range(_MIN_UNIT, upper + 1):
        pattern = re.compile(rf"(.{{{size}}})\1{{{_MIN_REPEATS - 1},}}")
        for match in pattern.finditer(compact):
            span = len(match.group(0))
            unit = match.group(1)
            count = span // len(unit)
            if best is None or span > best[2]:
                best = (unit, count, span)
    return best


def _collapse_run(text: str, unit: str) -> str:
    separator = r"[\s,，.。!！?？、;；:：\"'“”]*"
    pattern = re.compile(
        rf"(?:{re.escape(unit)}{separator}){{{_MIN_REPEATS},}}"
    )
    collapsed = pattern.sub(unit, text)
    return re.sub(r"\s{2,}", " ", collapsed).strip()
