"""Aligns translated TranscriptSegments to original-language segments.

When faster-whisper is run twice — once for transcription (original language)
and once in translate mode (English) — the two passes produce different
segmentations. This module pairs translated text back to original segments
using timestamp overlap.

Alignment is intentionally conservative: both the original segment AND the
translated segment must have at least MIN_OVERLAP_FRACTION of their respective
durations covered by the overlap window before a match is accepted. A weak
or ambiguous match results in translated_text=None rather than a forced guess.
"""

from dataclasses import dataclass

from ...services.asr.base import TranscriptSegment
from ...utils.text import join_texts

# Both sides must have at least this fraction of their duration covered
# by the overlap window for a match to be accepted.
_MIN_OVERLAP_FRACTION = 0.25


@dataclass
class AlignedSegment:
    """A TranscriptSegment paired with its translated counterpart (if any).

    ``translated_text`` is None when no sufficiently-overlapping translated
    segment was found, or when no translated segments were provided at all.
    """

    segment_id: str
    start: float
    end: float
    text: str                    # original-language text
    translated_text: str | None  # English (or target-language) text, or None
    language: str                # original language BCP-47 code
    speaker: str | None
    source: str


def align_translations(
    original: list[TranscriptSegment],
    translated: list[TranscriptSegment] | None,
) -> list[AlignedSegment]:
    """Pair each original segment with its translated text.

    Args:
        original: Segments in the source language, in chronological order.
        translated: Segments from a translate-mode ASR pass, or None if no
                    translation was requested.

    Returns:
        List of AlignedSegment in the same order as ``original``.
        ``translated_text`` is None for any segment that had no clear match.
    """
    if not translated:
        return [_to_aligned(seg, None) for seg in original]

    return [
        _to_aligned(seg, _find_translation(seg, translated))
        for seg in original
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_aligned(seg: TranscriptSegment, translated_text: str | None) -> AlignedSegment:
    return AlignedSegment(
        segment_id=seg.segment_id,
        start=seg.start,
        end=seg.end,
        text=seg.text,
        translated_text=translated_text,
        language=seg.language,
        speaker=seg.speaker,
        source=seg.source,
    )


def _find_translation(
    original: TranscriptSegment,
    translated_segs: list[TranscriptSegment],
) -> str | None:
    """Find translated text for one original segment.

    For each candidate translated segment, both overlap ratios must meet
    _MIN_OVERLAP_FRACTION:
    - overlap / original_duration  (how much of the original is covered)
    - overlap / translated_duration (how much of the translated seg is used)

    This double check rejects cases where a very long translated segment
    nominally 'covers' a short original but is mostly about other content,
    and also rejects tiny translated fragments that barely touch the original.
    """
    orig_duration = original.end - original.start
    if orig_duration <= 0:
        return None

    matched: list[str] = []

    for t in translated_segs:
        t_duration = t.end - t.start
        if t_duration <= 0:
            continue

        overlap = max(0.0, min(original.end, t.end) - max(original.start, t.start))
        if overlap <= 0:
            continue

        overlap_of_original = overlap / orig_duration
        overlap_of_translated = overlap / t_duration

        # Both sides must clear the threshold — conservative by design
        if overlap_of_original >= _MIN_OVERLAP_FRACTION and overlap_of_translated >= _MIN_OVERLAP_FRACTION:
            text = t.text.strip()
            if text:
                matched.append(text)

    if not matched:
        return None

    joined = join_texts(matched)
    return joined if joined else None
