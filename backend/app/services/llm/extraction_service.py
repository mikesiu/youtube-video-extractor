"""Runs prompt analysis and final extraction against relevant transcript chunks.

Two responsibilities:
  1. analyze_prompt — infers structured extraction targets from the user's prompt
  2. extract        — sends relevant chunks to the LLM and returns structured output

Callers are expected to filter chunks to only directly_relevant /
partially_relevant before calling extract().  Use
ClassificationService.filter_relevant_chunks() for that step.

Vague prompt handling
---------------------
analyze_prompt() calls build_normalized_prompt() from intent_rules to detect the
primary (and any secondary) intent, then expands the prompt with structured
expansion questions.  build_retrieval_query() appends BM25-friendly keywords on
top.  Neither the normalized prompt nor the retrieval query is ever shown to the
user — callers must preserve job.user_prompt separately for display.
"""

import logging

from ...utils.timecode import seconds_to_timecode
from .base import LLMProvider
from .intent_rules import (
    build_normalized_prompt,
    build_retrieval_query,
    preferred_highlight_hints,
    preferred_section_hints,
)
from .prompt_templates import (
    build_extraction_messages,
    build_full_transcript_messages,
    build_prompt_analysis_messages,
)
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

        Runs intent detection first (no LLM call).  The normalized prompt
        and retrieval query are derived from intent_rules and populated into
        PromptAnalysis for the rest of the pipeline to use.

        The original user_prompt is never modified and is not included in the
        returned PromptAnalysis — callers must preserve it for display.

        On JSON parse failure or missing keys, returns a safe fallback that
        uses the normalized prompt as the single extraction target so the
        pipeline can continue.

        Args:
            user_prompt: The raw user request.

        Returns:
            PromptAnalysis with all intent and normalization fields populated.
        """
        detection, normalized_prompt = build_normalized_prompt(user_prompt)
        retrieval_query = build_retrieval_query(user_prompt)
        section_hints = preferred_section_hints(user_prompt)
        highlight_hints = preferred_highlight_hints(user_prompt)

        logger.info(
            "ExtractionService.analyze_prompt: intent_type=%r  secondary=%r",
            detection.primary_intent,
            detection.secondary_intents,
        )

        messages = build_prompt_analysis_messages(
            normalized_prompt,
            intent_type=detection.primary_intent,
        )
        response = self._provider.chat(messages, json_mode=True)

        if response.parsed is None:
            logger.warning(
                "ExtractionService.analyze_prompt: unparseable response — "
                "falling back to normalized prompt as single target"
            )
            return _fallback_analysis(
                user_prompt, detection, normalized_prompt, retrieval_query, section_hints,
                highlight_hints,
            )

        parsed = response.parsed
        missing = _REQUIRED_ANALYSIS_KEYS - parsed.keys()
        if missing:
            logger.warning(
                "ExtractionService.analyze_prompt: missing keys %s — "
                "falling back to normalized prompt as single target",
                sorted(missing),
            )
            return _fallback_analysis(
                user_prompt, detection, normalized_prompt, retrieval_query, section_hints,
                highlight_hints,
            )

        targets = list(parsed.get("targets") or [normalized_prompt])
        if not targets:
            targets = [normalized_prompt]

        return PromptAnalysis(
            targets=targets,
            exclusions=list(parsed.get("exclusions") or []),
            intent_summary=str(parsed.get("intent_summary") or user_prompt),
            intent_type=detection.primary_intent,
            secondary_intents=detection.secondary_intents,
            normalized_prompt=normalized_prompt,
            retrieval_query=retrieval_query,
            section_hints=section_hints,
            highlight_hints=highlight_hints,
        )

    def _rescue_reformat(self, raw_output: str, parsed: dict) -> dict | None:
        """One-shot retry asking the LLM to reformat its own output into the required schema.

        Called when the model returns valid JSON but with wrong top-level keys.
        Returns the reformatted dict on success, or None if the retry also fails.
        """
        from .base import LLMMessage
        messages = [
            LLMMessage(
                role="system",
                content=(
                    'You will receive a JSON object. Reformat it into exactly this structure:\n'
                    '{"highlights": [...], "sections": [...]}\n'
                    'highlights items: {"title": str, "timestamp": str, "summary": str, "chunk_ids": [str]}\n'
                    'sections items: {"title": str, "points": [{"timestamp": str, "detail": str}], '
                    '"supporting_script": [{"chunk_id": str, "timestamp_start": str, "timestamp_end": str, "text": str}]}\n'
                    'Preserve all content. Output ONLY valid JSON, no prose.'
                ),
            ),
            LLMMessage(role="user", content=raw_output),
        ]
        try:
            resp = self._provider.chat(messages, json_mode=True)
            if resp.parsed and _REQUIRED_EXTRACTION_KEYS <= resp.parsed.keys():
                logger.info("ExtractionService._rescue_reformat: rescue succeeded")
                return resp.parsed
            logger.warning("ExtractionService._rescue_reformat: rescue response still missing keys")
        except Exception as exc:
            logger.warning("ExtractionService._rescue_reformat: rescue call failed — %s", exc)
        return None

    def extract(
        self,
        user_prompt: str,
        targets: list[str],
        relevant_chunks: list[ChunkClassification],
        section_hints: tuple[str, ...] = (),
        highlight_hints: tuple[str, ...] = (),
        output_mode: str = "highlights_first",
        output_language: str = "",
    ) -> ExtractionResult:
        """Generate highlights and sections from relevant transcript chunks.

        Only directly_relevant and partially_relevant chunks should be passed
        here.  Passing unfiltered chunks wastes the context window and may
        degrade output quality.

        On JSON parse failure, returns an empty ExtractionResult while
        preserving raw_llm_output for debugging.

        Args:
            user_prompt: The normalized/expanded prompt for the LLM context.
            targets: Extraction targets from analyze_prompt().
            relevant_chunks: Filtered list from ClassificationService.
            section_hints: Suggested section titles from PromptAnalysis.section_hints.
                Injected into the extraction prompt to guide section naming.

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

        messages = build_extraction_messages(
            user_prompt, targets, chunk_dicts,
            section_hints=section_hints,
            highlight_hints=highlight_hints,
            output_mode=output_mode,
            output_language=output_language,
        )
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
                "ExtractionService.extract: missing top-level keys %s — attempting rescue reformat",
                sorted(missing),
            )
            parsed = self._rescue_reformat(response.content, parsed) or parsed

        result = ExtractionResult(
            highlights=list(parsed.get("highlights") or []),
            sections=list(parsed.get("sections") or []),
            raw_llm_output=response.content,
        )
        if not result.highlights and not result.sections:

            logger.warning(
                "ExtractionService.extract: LLM returned no content "
                "(output_mode=%r, chunks=%d) — raw: %.300r",
                output_mode,
                len(relevant_chunks),
                response.content,
            )
        return result

    def extract_full_transcript(
        self,
        user_prompt: str,
        all_chunks: list[ChunkClassification],
        output_language: str = "",
        max_context_tokens: int = 32768,
    ) -> ExtractionResult:
        """Generate highlights and sections from the COMPLETE video transcript.

        Unlike extract(), this method sends every chunk to the LLM in one call
        without any prior BM25 retrieval or per-chunk classification.  This
        gives the LLM a full picture of the video and produces more coherent,
        comprehensive output for broad summaries and open-ended Q&A.

        A context guard truncates chunks from the end if the estimated token
        count would exceed 80% of max_context_tokens, logging a warning so
        the user knows content was dropped.

        Args:
            user_prompt: The original user prompt.
            all_chunks: Every transcript chunk in start_seconds order.
            output_language: BCP-47 output language (e.g. "zh-TW").
            max_context_tokens: Safety limit — truncate if estimated tokens exceed 80%.

        Returns:
            ExtractionResult with highlights, sections, and raw output.
        """
        if not all_chunks:
            logger.warning(
                "ExtractionService.extract_full_transcript: received zero chunks — "
                "returning empty result"
            )
            return ExtractionResult(highlights=[], sections=[], raw_llm_output="")

        # Context guard: estimate tokens (chars / 4) and truncate if needed.
        token_budget = int(max_context_tokens * 0.80)
        safe_chunks = _truncate_to_token_budget(all_chunks, token_budget)
        if len(safe_chunks) < len(all_chunks):
            logger.warning(
                "ExtractionService.extract_full_transcript: transcript too large for "
                "context window — truncated from %d to %d chunks (budget=%d tokens)",
                len(all_chunks),
                len(safe_chunks),
                token_budget,
            )

        chunk_dicts = [
            {
                "chunk_id": c.chunk_logical_id,
                "text": c.text,
                "timestamp_start": seconds_to_timecode(c.start_seconds),
                "timestamp_end": seconds_to_timecode(c.end_seconds),
            }
            for c in safe_chunks
        ]

        messages = build_full_transcript_messages(
            user_prompt,
            chunk_dicts,
            output_language=output_language,
        )
        response = self._provider.chat(messages, json_mode=True)

        if response.parsed is None:
            logger.warning(
                "ExtractionService.extract_full_transcript: unparseable response — "
                "raw_llm_output preserved, returning empty result"
            )
            return ExtractionResult(highlights=[], sections=[], raw_llm_output=response.content)

        parsed = response.parsed
        missing = _REQUIRED_EXTRACTION_KEYS - parsed.keys()
        if missing:
            logger.warning(
                "ExtractionService.extract_full_transcript: missing keys %s — "
                "attempting rescue reformat",
                sorted(missing),
            )
            parsed = self._rescue_reformat(response.content, parsed) or parsed

        result = ExtractionResult(
            highlights=list(parsed.get("highlights") or []),
            sections=list(parsed.get("sections") or []),
            raw_llm_output=response.content,
        )
        if not result.highlights and not result.sections:
            logger.warning(
                "ExtractionService.extract_full_transcript: LLM returned no content "
                "(chunks=%d) — raw: %.300r",
                len(safe_chunks),
                response.content,
            )
        return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _truncate_to_token_budget(
    chunks: list[ChunkClassification],
    token_budget: int,
) -> list[ChunkClassification]:
    """Return the longest prefix of chunks that fits within token_budget.

    Estimates tokens as total_chars // 4.  Chunks are kept in order so the
    beginning of the video is always included when truncation is needed.
    """
    total = 0
    for i, chunk in enumerate(chunks):
        total += len(chunk.text) // 4
        if total > token_budget:
            return chunks[:i]
    return chunks


def _fallback_analysis(
    user_prompt: str,
    detection,
    normalized_prompt: str,
    retrieval_query: str,
    section_hints: tuple[str, ...],
    highlight_hints: tuple[str, ...] = (),
) -> PromptAnalysis:
    return PromptAnalysis(
        targets=[normalized_prompt or user_prompt],
        exclusions=[],
        intent_summary=user_prompt,
        intent_type=detection.primary_intent,
        secondary_intents=detection.secondary_intents,
        normalized_prompt=normalized_prompt,
        retrieval_query=retrieval_query,
        section_hints=section_hints,
        highlight_hints=highlight_hints,
    )
