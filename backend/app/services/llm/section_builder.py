"""Shapes raw LLM extraction output into typed schema objects.

Validates required fields on every item.  Invalid items are dropped and the
dropped count is always logged — nothing is discarded silently.

No LLM calls are made here.  This module only transforms and validates.
"""

import logging
import math

from ...db.schemas import HighlightItem, SectionItem, SectionPoint, SupportingSnippet
from ...utils.text import derive_title_from_text, extract_opening_sentences
from ...utils.timecode import seconds_to_timecode
from .types import ChunkClassification

logger = logging.getLogger(__name__)

# chunk_ids is intentionally excluded from required fields: a 7B model often
# omits it while still producing a valid highlight.  The field defaults to []
# rather than causing the whole highlight to be silently dropped.
_HIGHLIGHT_REQUIRED: frozenset[str] = frozenset({"title", "timestamp", "summary"})
_SECTION_REQUIRED: frozenset[str] = frozenset({"title"})
_POINT_REQUIRED: frozenset[str] = frozenset({"timestamp", "detail"})
_SNIPPET_REQUIRED: frozenset[str] = frozenset({"timestamp_start", "timestamp_end", "text"})


def build_highlights(raw: list[dict]) -> list[HighlightItem]:
    """Convert raw LLM highlight dicts into typed HighlightItem objects.

    Any item missing required fields is dropped.  The total dropped count is
    logged at INFO level so it is visible without being noisy in normal runs.

    Args:
        raw: List of dicts from ExtractionResult.highlights.

    Returns:
        List of valid HighlightItem objects.
    """
    valid: list[HighlightItem] = []
    dropped = 0

    for item in raw:
        missing = _HIGHLIGHT_REQUIRED - item.keys()
        if missing:
            logger.warning(
                "section_builder: dropping highlight — missing keys %s: %r",
                sorted(missing),
                item,
            )
            dropped += 1
            continue
        valid.append(
            HighlightItem(
                title=str(item["title"]),
                timestamp=str(item["timestamp"]),
                summary=str(item["summary"]),
                chunk_ids=[str(cid) for cid in item.get("chunk_ids", [])],
            )
        )

    if dropped:
        logger.info(
            "section_builder: dropped %d of %d highlights due to missing fields",
            dropped,
            len(raw),
        )

    return valid


def build_sections(raw: list[dict]) -> list[SectionItem]:
    """Convert raw LLM section dicts into typed SectionItem objects.

    Sections missing required fields are dropped.  Malformed points and
    snippets within valid sections are also dropped, with counts logged per
    section.

    Args:
        raw: List of dicts from ExtractionResult.sections.

    Returns:
        List of valid SectionItem objects.
    """
    valid: list[SectionItem] = []
    dropped_sections = 0

    for item in raw:
        missing = _SECTION_REQUIRED - item.keys()
        if missing:
            logger.warning(
                "section_builder: dropping section — missing keys %s: %r",
                sorted(missing),
                item,
            )
            dropped_sections += 1
            continue

        section_title = str(item["title"])

        points, dropped_points = _build_points(item.get("points") or [])
        snippets, dropped_snippets = _build_snippets(item.get("supporting_script") or [])

        if dropped_points:
            logger.info(
                "section_builder: dropped %d malformed point(s) in section %r",
                dropped_points,
                section_title,
            )
        if dropped_snippets:
            logger.info(
                "section_builder: dropped %d malformed snippet(s) in section %r",
                dropped_snippets,
                section_title,
            )

        valid.append(
            SectionItem(
                title=section_title,
                points=points,
                supporting_script=snippets,
            )
        )

    if dropped_sections:
        logger.info(
            "section_builder: dropped %d of %d sections due to missing fields",
            dropped_sections,
            len(raw),
        )

    return valid


def generate_fallback_highlights(sections: list[SectionItem]) -> list[HighlightItem]:
    """Generate up to 5 highlights from section points when LLM produced none.

    Selects the top 2 richest points (by detail text length, as a proxy for
    specificity) from each section that has at least one point, until 5
    highlights have been collected.  No new content is invented — all output
    is drawn directly from validated section data.

    Args:
        sections: Validated sections from build_sections().

    Returns:
        Up to 5 HighlightItem objects derived from existing section content,
        or an empty list if no sections have points.
    """
    highlights: list[HighlightItem] = []
    _MAX_HIGHLIGHTS = 5
    _PER_SECTION = 2

    for section in sections:
        if not section.points or len(highlights) >= _MAX_HIGHLIGHTS:
            continue

        # Sort points by detail length descending; take up to _PER_SECTION per section
        sorted_points = sorted(section.points, key=lambda p: len(p.detail), reverse=True)
        for point in sorted_points[:_PER_SECTION]:
            highlights.append(
                HighlightItem(
                    title=section.title,
                    timestamp=point.timestamp,
                    summary=point.detail,
                    chunk_ids=[],  # section points do not carry chunk_id at this stage
                )
            )
            if len(highlights) >= _MAX_HIGHLIGHTS:
                break

    if highlights:
        logger.info(
            "section_builder: generated %d fallback highlight(s) from section points",
            len(highlights),
        )
    else:
        logger.info("section_builder: no section points available for fallback highlights")

    return highlights


# Fallback section constants.
# _MAX_POINTS_PER_FALLBACK_SECTION caps raw transcript points so sections stay
# readable.  _FALLBACK_POINT_MAX_CHARS limits each point to ~2 sentences so
# individual points do not become paragraph-length blocks.
_MAX_POINTS_PER_FALLBACK_SECTION: int = 3
_FALLBACK_POINT_MAX_CHARS: int = 200


def generate_fallback_sections(
    chunks: list[ChunkClassification],
    max_sections: int = 6,
) -> list[SectionItem]:
    """Create readable sections from chunks when the LLM produced none.

    Used as a last-resort fallback in full_detail mode when the LLM returns an
    empty sections array.  Chunks are grouped sequentially into at most
    max_sections sections.  Each section uses at most _MAX_POINTS_PER_FALLBACK_SECTION
    points, and each point is trimmed to the first complete sentence(s) within
    _FALLBACK_POINT_MAX_CHARS so the output stays concise.  Section titles are
    derived heuristically from the first chunk's text rather than raw timestamps.

    No content is synthesized or inferred.

    Args:
        chunks: Relevant ChunkClassification items, already filtered.
        max_sections: Maximum number of sections to produce.

    Returns:
        List of SectionItem objects, or empty list if chunks is empty.
    """
    if not chunks:
        return []

    group_size = max(1, math.ceil(len(chunks) / max_sections))
    sections: list[SectionItem] = []

    for i in range(0, len(chunks), group_size):
        group = chunks[i : i + group_size]
        first = group[0]

        # Derive a heuristic title from the first chunk's opening text.
        # Fall back to the start timecode if the text is empty or too short
        # to produce a useful title.
        title = derive_title_from_text(first.text) or (
            f"Content at {seconds_to_timecode(first.start_seconds)}"
        )

        # Take the first _MAX_POINTS_PER_FALLBACK_SECTION chunks from the group
        # and trim each to opening sentences so points are readable, not dumps.
        points: list[SectionPoint] = []
        for c in group[:_MAX_POINTS_PER_FALLBACK_SECTION]:
            detail = extract_opening_sentences(c.text, max_chars=_FALLBACK_POINT_MAX_CHARS)
            if detail:
                points.append(
                    SectionPoint(
                        timestamp=seconds_to_timecode(c.start_seconds),
                        detail=detail,
                    )
                )

        if points:
            sections.append(SectionItem(title=title, points=points, supporting_script=[]))

    logger.info(
        "section_builder: generated %d fallback section(s) from %d chunks",
        len(sections),
        len(chunks),
    )
    return sections


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_points(raw_points: list[dict]) -> tuple[list[SectionPoint], int]:
    valid: list[SectionPoint] = []
    dropped = 0
    for p in raw_points:
        if not isinstance(p, dict):
            dropped += 1
            continue
        missing = _POINT_REQUIRED - p.keys()
        if missing:
            dropped += 1
            continue
        valid.append(SectionPoint(timestamp=str(p["timestamp"]), detail=str(p["detail"])))
    return valid, dropped


def _build_snippets(raw_snippets: list[dict]) -> tuple[list[SupportingSnippet], int]:
    valid: list[SupportingSnippet] = []
    dropped = 0
    for s in raw_snippets:
        if not isinstance(s, dict):
            dropped += 1
            continue
        missing = _SNIPPET_REQUIRED - s.keys()
        if missing:
            dropped += 1
            continue
        valid.append(
            SupportingSnippet(
                timestamp_start=str(s["timestamp_start"]),
                timestamp_end=str(s["timestamp_end"]),
                text=str(s["text"]),
            )
        )
    return valid, dropped
