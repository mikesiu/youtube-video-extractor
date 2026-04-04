"""Groups AlignedSegments into Chunks for LLM classification.

A Chunk is a contiguous window of transcript covering roughly 30–90 seconds
or 400–1200 characters. It carries:
- the joined original-language text
- the joined translated text (if any segment in the window was translated)
- the segment IDs of every constituent segment, in original order

The algorithm is a greedy forward pass. It accumulates segments and closes
the current chunk when hard caps are hit, or when both soft targets are met
at a natural break point (sentence boundary or a pause between segments).
"""

from dataclasses import dataclass, field

from ...services.transcript.aligner import AlignedSegment
from ...utils.text import char_count, ends_with_sentence_boundary, join_texts


@dataclass
class Chunk:
    """A window of consecutive AlignedSegments ready for LLM processing."""

    chunk_id: str                    # e.g. "chunk_00000"
    start: float                     # seconds — from first segment
    end: float                       # seconds — from last segment
    text: str                        # joined original-language text
    translated_text: str | None      # joined translation, or None
    segment_ids: list[str] = field(default_factory=list)
    # segment_ids are stored in the order segments were accumulated.
    # They are NOT deduplicated — if a merged segment appears once it
    # appears once; if the caller passes the same segment twice it will
    # appear twice. Callers are responsible for clean input.
    language: str = ""
    source: str = ""


@dataclass
class ChunkConfig:
    """Thresholds that control when a chunk is closed."""

    min_duration_seconds: float = 30.0
    max_duration_seconds: float = 90.0
    min_chars: int = 400
    max_chars: int = 1200
    natural_break_gap_seconds: float = 2.0


def chunk_segments(
    segments: list[AlignedSegment],
    config: ChunkConfig | None = None,
) -> list[Chunk]:
    """Group AlignedSegments into Chunks.

    Args:
        segments: Aligned segments in chronological order.
        config: Chunking thresholds. Uses sensible defaults if None.

    Returns:
        List of Chunk. Empty input returns an empty list.
        The last chunk may be shorter than the soft targets if the input
        is exhausted before thresholds are met.
    """
    if not segments:
        return []

    cfg = config or ChunkConfig()
    chunks: list[Chunk] = []
    window: list[AlignedSegment] = []

    for i, seg in enumerate(segments):
        window.append(seg)

        duration = window[-1].end - window[0].start
        chars = char_count(" ".join(s.text for s in window))
        is_last = i == len(segments) - 1

        # Hard caps: close immediately regardless of natural breaks
        force_close = duration >= cfg.max_duration_seconds or chars >= cfg.max_chars

        # Soft targets: close only at a natural break
        soft_met = duration >= cfg.min_duration_seconds and chars >= cfg.min_chars

        if soft_met and not force_close:
            # Look for a natural break: sentence end or a pause before next segment
            at_break = is_last
            if not is_last:
                next_gap = segments[i + 1].start - seg.end
                at_break = (
                    ends_with_sentence_boundary(seg.text)
                    or next_gap >= cfg.natural_break_gap_seconds
                )
            should_close = at_break
        else:
            should_close = force_close

        if should_close or is_last:
            chunks.append(_build_chunk(window, len(chunks)))
            window = []

    return chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_chunk(segments: list[AlignedSegment], index: int) -> Chunk:
    """Build a Chunk from a non-empty window of AlignedSegments."""
    # segment_ids in original order — never deduplicate silently
    segment_ids = [s.segment_id for s in segments]

    original_texts = [s.text for s in segments if s.text.strip()]
    translated_parts = [
        s.translated_text
        for s in segments
        if s.translated_text and s.translated_text.strip()
    ]

    return Chunk(
        chunk_id=f"chunk_{index:05d}",
        start=segments[0].start,
        end=segments[-1].end,
        text=join_texts(original_texts),
        translated_text=join_texts(translated_parts) if translated_parts else None,
        segment_ids=segment_ids,
        language=segments[0].language,
        source=segments[0].source,
    )
