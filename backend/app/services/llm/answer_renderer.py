"""Assembles the final ResultResponse from upstream LLM layer outputs.

This is the only file in the LLM layer that imports from db/schemas.  It is a
thin assembly function — no LLM calls, no business logic.

Timestamps, chunk_ids, and supporting evidence in highlights and sections are
passed through exactly as section_builder produced them.  Nothing is dropped
or transformed here.
"""

from ...db.schemas import RequestMeta, ResultResponse, VideoMeta
from .section_builder import build_highlights, build_sections
from .types import ExtractionResult


def render_result(
    job_id: str,
    video_meta: VideoMeta | None,
    request_meta: RequestMeta,
    extraction: ExtractionResult,
) -> ResultResponse:
    """Build the final API result from extraction output.

    Highlights preserve:
      - title, timestamp, summary
      - chunk_ids (direct references back to transcript chunks)

    Sections preserve:
      - title
      - points with timestamps and specific evidence
      - supporting_script with timestamp_start, timestamp_end, and verbatim text

    Args:
        job_id: The job this result belongs to.
        video_meta: Video metadata, or None if not yet available.
        request_meta: The original extraction request parameters.
        extraction: Output from ExtractionService.extract().

    Returns:
        ResultResponse ready for serialisation and API response.
    """
    highlights = build_highlights(extraction.highlights)
    sections = build_sections(extraction.sections)

    return ResultResponse(
        job_id=job_id,
        video=video_meta,
        request=request_meta,
        highlights=highlights,
        sections=sections,
    )
