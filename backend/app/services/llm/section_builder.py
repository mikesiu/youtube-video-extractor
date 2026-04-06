"""Shapes raw LLM extraction output into typed schema objects.

Validates required fields on every item.  Invalid items are dropped and the
dropped count is always logged — nothing is discarded silently.

No LLM calls are made here.  This module only transforms and validates.
"""

import logging

from ...db.schemas import HighlightItem, SectionItem, SectionPoint, SupportingSnippet

logger = logging.getLogger(__name__)

_HIGHLIGHT_REQUIRED: frozenset[str] = frozenset({"title", "timestamp", "summary", "chunk_ids"})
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
    """Generate 1–3 highlights from section points when LLM produced none.

    Selects the richest point (longest detail text, as a proxy for specificity)
    from each of the top 3 sections that have at least one point.  No new
    content is invented — all output is drawn directly from validated section
    data.

    Args:
        sections: Validated sections from build_sections().

    Returns:
        Up to 3 HighlightItem objects derived from existing section content,
        or an empty list if no sections have points.
    """
    highlights: list[HighlightItem] = []

    for section in sections:
        if not section.points:
            continue

        # Prefer the point with the most detail text (longer = more specific)
        best_point = max(section.points, key=lambda p: len(p.detail))

        highlights.append(
            HighlightItem(
                title=section.title,
                timestamp=best_point.timestamp,
                summary=best_point.detail,
                chunk_ids=[],  # section points do not carry chunk_id at this stage
            )
        )

        if len(highlights) >= 3:
            break

    if highlights:
        logger.info(
            "section_builder: generated %d fallback highlight(s) from section points",
            len(highlights),
        )
    else:
        logger.info("section_builder: no section points available for fallback highlights")

    return highlights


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
