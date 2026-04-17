"""Normalizes raw ASR and caption output to the canonical TranscriptSegment shape."""

from typing import Any, Iterable

from ...utils.asr_corrections import apply_asr_corrections
from ..youtube.caption_service import CaptionSegment
from .base import TranscriptSegment


def normalize_faster_whisper(
    segments: Iterable[Any],
    language: str,
    source: str = "faster_whisper",
) -> list[TranscriptSegment]:
    """Convert faster-whisper segment objects to TranscriptSegment.

    Args:
        segments: Iterable of faster_whisper.TranscriptionSegment (may be a generator).
        language: Language code detected or provided during transcription.
        source: Source label written into each segment's .source field.

    Returns:
        List of TranscriptSegment with blank segments removed.
    """
    result: list[TranscriptSegment] = []
    for i, seg in enumerate(segments):
        text = apply_asr_corrections(seg.text.strip())
        if not text:
            continue
        result.append(
            TranscriptSegment(
                segment_id=f"seg_{i:05d}",
                start=float(seg.start),
                end=float(seg.end),
                text=text,
                language=language,
                speaker=None,
                source=source,
            )
        )
    return result


def normalize_captions(
    segments: list[CaptionSegment],
    source: str = "youtube_captions",
) -> list[TranscriptSegment]:
    """Convert CaptionSegment objects (from caption_service) to TranscriptSegment.

    Args:
        segments: List of CaptionSegment from caption_service.fetch_captions().
        source: Source label written into each segment's .source field.

    Returns:
        List of TranscriptSegment with blank segments removed.
    """
    return [
        TranscriptSegment(
            segment_id=seg.segment_id,
            start=seg.start,
            end=seg.end,
            text=seg.text,
            language=seg.language,
            speaker=None,
            source=source,
        )
        for seg in segments
        if seg.text.strip()
    ]
