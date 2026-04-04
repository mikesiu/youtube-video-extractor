"""Merges short consecutive TranscriptSegments before chunking.

faster-whisper (and some caption sources) can produce very short segments —
one or two words, sub-second duration. These are noisy for the LLM. The
merger combines adjacent short segments into more readable units.
"""

from dataclasses import dataclass

from ...services.asr.base import TranscriptSegment
from ...utils.text import char_count, join_texts


@dataclass
class MergeConfig:
    """Controls when adjacent segments are merged.

    A pending segment is merged with the next one when:
    - The pending segment is shorter than ``min_segment_chars``, AND
    - The gap between them is no wider than ``max_gap_seconds``.

    Once the pending segment reaches ``min_segment_chars`` it is closed
    out regardless of the gap.
    """

    max_gap_seconds: float = 0.5
    min_segment_chars: int = 30


def merge_segments(
    segments: list[TranscriptSegment],
    config: MergeConfig | None = None,
) -> list[TranscriptSegment]:
    """Merge short adjacent segments into longer ones.

    Args:
        segments: Normalised ASR or caption segments in chronological order.
        config: Merge thresholds. Uses sensible defaults if None.

    Returns:
        New list of TranscriptSegment. The original list is not modified.
        Empty input returns an empty list.
    """
    if not segments:
        return []

    cfg = config or MergeConfig()
    result: list[TranscriptSegment] = []
    pending = _copy(segments[0])

    for nxt in segments[1:]:
        gap = nxt.start - pending.end
        pending_short = char_count(pending.text) < cfg.min_segment_chars

        if pending_short and gap <= cfg.max_gap_seconds:
            # Extend the pending segment to absorb this one
            pending = TranscriptSegment(
                segment_id=pending.segment_id,   # keep first seg's ID for traceability
                start=pending.start,
                end=nxt.end,
                text=join_texts([pending.text, nxt.text]),
                language=pending.language,
                speaker=pending.speaker,
                source=pending.source,
            )
        else:
            result.append(pending)
            pending = _copy(nxt)

    result.append(pending)
    return result


def _copy(seg: TranscriptSegment) -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=seg.segment_id,
        start=seg.start,
        end=seg.end,
        text=seg.text,
        language=seg.language,
        speaker=seg.speaker,
        source=seg.source,
    )
