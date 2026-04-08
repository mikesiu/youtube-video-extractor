"""Shared dataclasses for the LLM layer.

These types flow between classification_service, extraction_service,
section_builder, and answer_renderer.  Keeping them here avoids circular
imports and makes the data shapes easy to find.
"""

from dataclasses import dataclass, field


@dataclass
class ChunkClassification:
    """Classification result for a single transcript chunk."""

    chunk_db_id: str           # transcript_chunks.id UUID PK
    chunk_logical_id: str      # e.g. "chunk_00000"
    start_seconds: float
    end_seconds: float
    text: str
    translated_text: str | None
    # One of: directly_relevant | partially_relevant | filler | sponsor |
    #         intro_outro | unrelated
    label: str
    confidence: float          # 0.0–1.0 as returned by the LLM
    matched_targets: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class PromptAnalysis:
    """Structured extraction targets inferred from the user's prompt."""

    targets: list[str]         # specific things to look for in the transcript
    exclusions: list[str]      # things to skip (sponsorships, intros, etc.)
    intent_summary: str        # one-sentence description of what the user wants
    intent_type: str = "general"
    # Secondary intents detected alongside the primary (e.g. comparison + recommendation).
    # At most 2, from detect_intents().secondary_intents.
    secondary_intents: tuple[str, ...] = field(default_factory=tuple)
    # normalized_prompt: original prompt + intent expansion questions (never shown to user)
    normalized_prompt: str = ""
    # retrieval_query: normalized_prompt + keywords_for_retrieval tail for better BM25 recall
    retrieval_query: str = ""
    # section_hints: suggested section titles from the primary (and secondary) intent rules
    section_hints: tuple[str, ...] = field(default_factory=tuple)
    # highlight_hints: suggested highlight angles from the primary (and secondary) intent rules
    highlight_hints: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class ExtractionResult:
    """Raw LLM extraction output before final schema assembly."""

    highlights: list[dict]     # raw dicts matching HighlightItem shape
    sections: list[dict]       # raw dicts matching SectionItem shape
    raw_llm_output: str        # full LLM response text, preserved for debugging
