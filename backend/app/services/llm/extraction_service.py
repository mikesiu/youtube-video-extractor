"""Runs prompt analysis and final extraction against relevant transcript chunks.

Two responsibilities:
  1. analyze_prompt — infers structured extraction targets from the user's prompt
  2. extract        — sends relevant chunks to the LLM and returns structured output

Callers are expected to filter chunks to only directly_relevant /
partially_relevant before calling extract().  Use
ClassificationService.filter_relevant_chunks() for that step.
"""

import logging

from ...utils.timecode import seconds_to_timecode
from .base import LLMProvider
from .prompt_templates import build_extraction_messages, build_prompt_analysis_messages
from .types import ChunkClassification, ExtractionResult, PromptAnalysis

logger = logging.getLogger(__name__)

_REQUIRED_ANALYSIS_KEYS: frozenset[str] = frozenset({"targets", "exclusions", "intent_summary"})
_REQUIRED_EXTRACTION_KEYS: frozenset[str] = frozenset({"highlights", "sections"})


class ExtractionService:
    """Handles prompt analysis and final content extraction."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def analyze_prompt(self, user_prompt: str) -> PromptAnalysis:
        """Infer structured extraction targets from the user's prompt.

        On JSON parse failure or missing keys, returns a safe fallback that
        uses the raw prompt as the single extraction target so the pipeline
        can continue.

        Args:
            user_prompt: The raw user request.

        Returns:
            PromptAnalysis with targets, exclusions, and intent_summary.
        """
        messages = build_prompt_analysis_messages(user_prompt)
        response = self._provider.chat(messages, json_mode=True)

        if response.parsed is None:
            logger.warning(
                "ExtractionService.analyze_prompt: unparseable response — "
                "falling back to raw prompt as single target"
            )
            return _fallback_analysis(user_prompt)

        parsed = response.parsed
        missing = _REQUIRED_ANALYSIS_KEYS - parsed.keys()
        if missing:
            logger.warning(
                "ExtractionService.analyze_prompt: missing keys %s — "
                "falling back to raw prompt as single target",
                sorted(missing),
            )
            return _fallback_analysis(user_prompt)

        targets = list(parsed.get("targets") or [user_prompt])
        if not targets:
            # LLM returned an empty list — still need something to classify against
            targets = [user_prompt]

        return PromptAnalysis(
            targets=targets,
            exclusions=list(parsed.get("exclusions") or []),
            intent_summary=str(parsed.get("intent_summary") or user_prompt),
        )

    def extract(
        self,
        user_prompt: str,
        targets: list[str],
        relevant_chunks: list[ChunkClassification],
    ) -> ExtractionResult:
        """Generate highlights and sections from relevant transcript chunks.

        Only directly_relevant and partially_relevant chunks should be passed
        here.  Passing unfiltered chunks wastes the context window and may
        degrade output quality.

        On JSON parse failure, returns an empty ExtractionResult while
        preserving raw_llm_output for debugging.

        Args:
            user_prompt: The user's original request.
            targets: Extraction targets from analyze_prompt().
            relevant_chunks: Filtered list from ClassificationService.

        Returns:
            ExtractionResult with highlights, sections, and raw output.
        """
        if not relevant_chunks:
            logger.warning(
                "ExtractionService.extract: received zero relevant chunks — "
                "returning empty result"
            )
            return ExtractionResult(highlights=[], sections=[], raw_llm_output="")

        chunk_dicts = [
            {
                "chunk_id": c.chunk_logical_id,
                "text": c.text,
                "timestamp_start": seconds_to_timecode(c.start_seconds),
                "timestamp_end": seconds_to_timecode(c.end_seconds),
                "label": c.label,
            }
            for c in relevant_chunks
        ]

        messages = build_extraction_messages(user_prompt, targets, chunk_dicts)
        response = self._provider.chat(messages, json_mode=True)

        if response.parsed is None:
            logger.warning(
                "ExtractionService.extract: unparseable extraction response — "
                "raw_llm_output preserved, returning empty result"
            )
            return ExtractionResult(highlights=[], sections=[], raw_llm_output=response.content)

        parsed = response.parsed
        missing = _REQUIRED_EXTRACTION_KEYS - parsed.keys()
        if missing:
            logger.warning(
                "ExtractionService.extract: missing top-level keys %s in extraction response",
                sorted(missing),
            )

        return ExtractionResult(
            highlights=list(parsed.get("highlights") or []),
            sections=list(parsed.get("sections") or []),
            raw_llm_output=response.content,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _fallback_analysis(user_prompt: str) -> PromptAnalysis:
    return PromptAnalysis(
        targets=[user_prompt],
        exclusions=[],
        intent_summary=user_prompt,
    )
