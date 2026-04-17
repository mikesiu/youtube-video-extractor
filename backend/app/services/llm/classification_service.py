"""Classifies retrieved transcript chunks against the user's extraction targets.

Each chunk is sent to the LLM individually to avoid context overflow with 7B
models.  The full classification list is returned so callers can inspect or
log all labels.  Use filter_relevant_chunks() to isolate the chunks that
should go into final extraction.
"""

import logging

from ..retrieval.types import RetrievalResult
from ...utils.timecode import seconds_to_timecode
from .base import LLMProvider
from .prompt_templates import build_chunk_classification_messages
from .types import ChunkClassification

logger = logging.getLogger(__name__)

RELEVANT_LABELS: frozenset[str] = frozenset({"directly_relevant", "partially_relevant"})

_VALID_LABELS: frozenset[str] = frozenset({
    "directly_relevant",
    "partially_relevant",
    "filler",
    "sponsor",
    "intro_outro",
    "unrelated",
})

_REQUIRED_KEYS: frozenset[str] = frozenset({
    "chunk_id",
    "label",
    "confidence",
    "matched_targets",
    "reasons",
})


class ClassificationService:
    """Classifies transcript chunks using an LLM provider."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def classify_chunks(
        self,
        user_prompt: str,
        targets: list[str],
        chunks: list[RetrievalResult],
        normalized_prompt: str | None = None,
        output_mode: str = "highlights_first",
        output_language: str = "",
    ) -> list[ChunkClassification]:
        """Classify every chunk and return the full result list.

        Labels are preserved as-is so callers can log, inspect, or store all
        classifications.  To get only extraction-worthy chunks, pass the
        returned list to filter_relevant_chunks().

        Args:
            user_prompt: The user's original request (used as fallback only).
            targets: Extraction targets from PromptAnalysis.targets.
            chunks: Retrieval results to classify.
            normalized_prompt: Expanded prompt from PromptAnalysis.normalized_prompt.
                Used instead of user_prompt when classifying chunks so the LLM
                sees the richer query.  Falls back to user_prompt if not provided.
            output_mode: Passed to the classification prompt.  "full_detail" uses
                inclusive classification so more chunks survive filtering.

        Returns:
            One ChunkClassification per input chunk, in the same order.
        """
        effective_prompt = normalized_prompt or user_prompt
        results: list[ChunkClassification] = []
        for chunk in chunks:
            results.append(self._classify_one(
                effective_prompt, targets, chunk,
                output_mode=output_mode, output_language=output_language,
            ))
        return results

    def filter_relevant_chunks(
        self,
        classifications: list[ChunkClassification],
    ) -> list[ChunkClassification]:
        """Return only directly_relevant and partially_relevant chunks.

        Args:
            classifications: Full list returned by classify_chunks().

        Returns:
            Subset with label in RELEVANT_LABELS, order preserved.
        """
        return [c for c in classifications if c.label in RELEVANT_LABELS]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _classify_one(
        self,
        user_prompt: str,
        targets: list[str],
        chunk: RetrievalResult,
        output_mode: str = "highlights_first",
        output_language: str = "",
    ) -> ChunkClassification:
        ts_start = seconds_to_timecode(chunk.start_seconds)
        ts_end = seconds_to_timecode(chunk.end_seconds)

        messages = build_chunk_classification_messages(
            user_prompt=user_prompt,
            targets=targets,
            chunk_text=chunk.text,
            chunk_id=chunk.chunk_logical_id,
            timestamp_start=ts_start,
            timestamp_end=ts_end,
            output_mode=output_mode,
            output_language=output_language,
        )

        response = self._provider.chat(messages, json_mode=True)

        if response.parsed is None:
            logger.warning(
                "ClassificationService: unparseable response for chunk %r — assigning fallback",
                chunk.chunk_logical_id,
            )
            return _fallback_classification(chunk, output_mode)

        parsed = response.parsed
        missing = _REQUIRED_KEYS - parsed.keys()
        if missing:
            logger.warning(
                "ClassificationService: missing keys %s in response for chunk %r — "
                "assigning fallback",
                sorted(missing),
                chunk.chunk_logical_id,
            )
            return _fallback_classification(chunk, output_mode)

        label = str(parsed.get("label", "unrelated"))
        if label not in _VALID_LABELS:
            logger.warning(
                "ClassificationService: unknown label %r for chunk %r — using 'unrelated'",
                label,
                chunk.chunk_logical_id,
            )
            label = "unrelated"

        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        return ChunkClassification(
            chunk_db_id=chunk.chunk_db_id,
            chunk_logical_id=chunk.chunk_logical_id,
            start_seconds=chunk.start_seconds,
            end_seconds=chunk.end_seconds,
            text=chunk.text,
            translated_text=chunk.translated_text,
            label=label,
            confidence=confidence,
            matched_targets=list(parsed.get("matched_targets", [])),
            reasons=list(parsed.get("reasons", [])),
        )


def _fallback_classification(
    chunk: RetrievalResult,
    output_mode: str = "highlights_first",
) -> ChunkClassification:
    # In full_detail mode, a parse failure should not silently discard the chunk.
    # Defaulting to "partially_relevant" keeps the chunk in the extraction pool
    # so it can still contribute to sections.
    label = "partially_relevant" if output_mode == "full_detail" else "unrelated"
    return ChunkClassification(
        chunk_db_id=chunk.chunk_db_id,
        chunk_logical_id=chunk.chunk_logical_id,
        start_seconds=chunk.start_seconds,
        end_seconds=chunk.end_seconds,
        text=chunk.text,
        translated_text=chunk.translated_text,
        label=label,
        confidence=0.0,
        matched_targets=[],
        reasons=[],
    )
