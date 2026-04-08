"""Tests for output_mode differentiation across the extraction pipeline.

All tests are pure-unit: no database, no LLM calls, no network.
Retrieval tests use unittest.mock to verify the correct top_k is forwarded.

Run from backend/ with:
    pytest tests/test_output_mode.py -v
"""

from unittest.mock import MagicMock, call, patch

import pytest

from app.services.llm.intent_rules import (
    build_normalized_prompt,
    detect_intents,
)
from app.services.llm.prompt_templates import (
    build_chunk_classification_messages,
    build_extraction_messages,
    build_prompt_analysis_messages,
)
from app.services.jobs.worker_tasks import _retrieve_chunks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_CHUNK = {
    "chunk_id": "chunk_00001",
    "text": "Today we're going to talk about Python performance optimisation.",
    "timestamp_start": "00:00:10",
    "timestamp_end": "00:00:30",
    "label": "directly_relevant",
}


class _FakeSettings:
    retrieval_top_k = 10
    retrieval_top_k_full_detail = 25
    enable_embedding_retrieval = False


# ---------------------------------------------------------------------------
# Intent detection — broad_overview
# ---------------------------------------------------------------------------


class TestBroadOverviewIntentDetection:
    """broad_overview should be detected for vague full-content prompts."""

    @pytest.mark.parametrize("prompt", [
        "provide the details of the video",
        "give me a full breakdown",
        "tell me everything",
        "give me an overview",
        "summarize the video",
        "what is the video about",
        "what happened in the video",
        "provide a detailed breakdown",
        "cover everything that was discussed",
        "give me the full picture",
    ])
    def test_broad_overview_detected(self, prompt: str) -> None:
        result = detect_intents(prompt)
        assert result.primary_intent == "broad_overview", (
            f"Expected broad_overview for {prompt!r}, got {result.primary_intent!r}"
        )

    def test_broad_overview_expansion_has_at_least_five_questions(self) -> None:
        _, normalized = build_normalized_prompt("provide the details of the video")
        # The normalized prompt joins expansion questions into the text; confirm
        # that the broad set of questions is present by checking key phrases.
        assert "main topics" in normalized.lower() or "themes" in normalized.lower()
        assert "sequence" in normalized.lower() or "progression" in normalized.lower()
        assert "conclusions" in normalized.lower() or "takeaways" in normalized.lower()


# ---------------------------------------------------------------------------
# Intent ordering — specific intents are not displaced by broad_overview
# ---------------------------------------------------------------------------


class TestBroadOverviewDoesNotOverrideSpecificIntents:
    """Specific intents must remain primary when their patterns match."""

    @pytest.mark.parametrize("prompt, expected_primary", [
        ("compare these two models", "comparison"),
        ("what are the pros and cons", "pros_cons"),
        ("how do I set this up step by step", "how_to"),
        ("what are the steps in the workflow", "steps"),
        ("can you recommend the best option", "recommendation"),
        ("what mistakes should I avoid", "mistakes"),
        ("review this tool", "review"),
        ("what are the main features", "features_capabilities"),
    ])
    def test_specific_intent_is_primary(self, prompt: str, expected_primary: str) -> None:
        result = detect_intents(prompt)
        assert result.primary_intent == expected_primary, (
            f"For {prompt!r}: expected {expected_primary!r}, got {result.primary_intent!r}"
        )

    def test_broad_overview_may_be_secondary_to_specific_intent(self) -> None:
        """A prompt with a specific intent AND a broad phrasing keeps the
        specific intent primary but may include broad_overview as secondary."""
        result = detect_intents("compare these two and give me a full breakdown")
        assert result.primary_intent == "comparison"
        # broad_overview is optional as secondary; this asserts the primary is correct.


# ---------------------------------------------------------------------------
# Prompt analysis — target count guidance
# ---------------------------------------------------------------------------


class TestPromptAnalysisTargetCount:
    def test_broad_overview_requests_more_targets(self) -> None:
        messages = build_prompt_analysis_messages("tell me everything", intent_type="broad_overview")
        system_text = messages[0].content
        assert "at least 5" in system_text
        assert "no more than 12" in system_text

    def test_other_intents_use_standard_target_count(self) -> None:
        for intent in ("comparison", "how_to", "steps", "general"):
            messages = build_prompt_analysis_messages("some prompt", intent_type=intent)
            system_text = messages[0].content
            assert "at least 3" in system_text, f"Expected standard count for intent {intent!r}"
            assert "no more than 8" in system_text


# ---------------------------------------------------------------------------
# Retrieval — top_k varies by output_mode
# ---------------------------------------------------------------------------


class TestRetrievalTopK:
    def test_full_detail_uses_full_detail_top_k(self) -> None:
        mock_db = MagicMock()
        with patch("app.services.jobs.worker_tasks.KeywordRetriever") as mock_kr:
            mock_kr.return_value.search.return_value = []
            _retrieve_chunks(mock_db, "t1", "query", _FakeSettings(), "full_detail")
            mock_kr.return_value.search.assert_called_once_with("query", top_k=25)

    def test_highlights_first_uses_base_top_k(self) -> None:
        mock_db = MagicMock()
        with patch("app.services.jobs.worker_tasks.KeywordRetriever") as mock_kr:
            mock_kr.return_value.search.return_value = []
            _retrieve_chunks(mock_db, "t1", "query", _FakeSettings(), "highlights_first")
            mock_kr.return_value.search.assert_called_once_with("query", top_k=10)

    def test_default_mode_uses_base_top_k(self) -> None:
        """When output_mode is omitted the safe default is highlights_first."""
        mock_db = MagicMock()
        with patch("app.services.jobs.worker_tasks.KeywordRetriever") as mock_kr:
            mock_kr.return_value.search.return_value = []
            _retrieve_chunks(mock_db, "t1", "query", _FakeSettings())
            mock_kr.return_value.search.assert_called_once_with("query", top_k=10)


# ---------------------------------------------------------------------------
# Classification prompt — full_detail is more inclusive
# ---------------------------------------------------------------------------


class TestClassificationPrompt:
    def test_full_detail_classification_errs_toward_inclusion(self) -> None:
        messages = build_chunk_classification_messages(
            "provide details", ["topic A"], "chunk text", "c1",
            "00:00:00", "00:00:10", output_mode="full_detail",
        )
        system_text = messages[0].content.lower()
        assert "err toward inclusion" in system_text or "inclusion" in system_text

    def test_highlights_first_classification_prefers_precision(self) -> None:
        messages = build_chunk_classification_messages(
            "what are the key points", ["key points"], "chunk text", "c1",
            "00:00:00", "00:00:10", output_mode="highlights_first",
        )
        system_text = messages[0].content.lower()
        assert "precision" in system_text or "directly answers" in system_text


# ---------------------------------------------------------------------------
# Extraction prompt — depth instructions differ by mode
# ---------------------------------------------------------------------------


class TestExtractionPromptDepth:
    def test_full_detail_contains_broad_coverage_instruction(self) -> None:
        messages = build_extraction_messages(
            "provide the details", ["main content"], [_SAMPLE_CHUNK],
            output_mode="full_detail",
        )
        system_text = messages[0].content
        # full_detail should instruct comprehensive coverage (no fixed numeric targets
        # that would conflict with the hallucination guard and cause empty output)
        assert "coverage" in system_text.lower() or "completeness" in system_text.lower()
        # Should be content-driven, not fixed-count
        assert "as many" in system_text.lower() or "every" in system_text.lower()

    def test_highlights_first_contains_focused_instruction(self) -> None:
        messages = build_extraction_messages(
            "what are the highlights", ["key insight"], [_SAMPLE_CHUNK],
            output_mode="highlights_first",
        )
        system_text = messages[0].content
        assert "3–5 most important highlights" in system_text

    def test_full_detail_supporting_script_is_selective_not_exhaustive(self) -> None:
        """full_detail should prefer the most important chunks, not require all."""
        messages = build_extraction_messages(
            "full breakdown", ["topic"], [_SAMPLE_CHUNK],
            output_mode="full_detail",
        )
        system_text = messages[0].content
        # Must instruct selective supporting_script, not exhaustive
        assert "most important" in system_text.lower() or "best illustrate" in system_text.lower()
        # Must explicitly say all chunks are not required
        assert "do not need to include every chunk" in system_text.lower() or "1–2 chunks" in system_text

    def test_full_detail_retains_no_hallucination_constraint(self) -> None:
        """Depth instructions must not override the core anti-hallucination rule."""
        messages = build_extraction_messages(
            "give me everything", ["all content"], [_SAMPLE_CHUNK],
            output_mode="full_detail",
        )
        system_text = messages[0].content
        # Core anti-hallucination rules must still be present
        assert "hallucinate" in system_text.lower() or "not present in the text" in system_text.lower()
        assert "fabricat" in system_text.lower()

    def test_full_detail_prohibits_thin_sections_without_evidence(self) -> None:
        """full_detail must not create empty or fabricated sections when content is limited.

        This covers the case where only a small number of chunks survive retrieval
        (e.g. a short or narrowly-transcribed video).  The instruction must:
        - explicitly tell the LLM to omit unsupported section topics
        - NOT impose a fixed minimum section count that forces hallucination
        """
        messages = build_extraction_messages(
            "provide the full details", ["complete content"], [_SAMPLE_CHUNK],
            output_mode="full_detail",
        )
        system_text = messages[0].content
        # Must guard against fabricating unsupported sections
        assert "genuine evidence" in system_text or "no support" in system_text or "omit" in system_text.lower()
        # Must NOT have a fixed minimum section count (that was the root cause of empty output)
        assert "aim for 4" not in system_text
        # Coverage/completeness instruction must still be present
        assert "coverage" in system_text.lower() or "completeness" in system_text.lower()

    def test_section_hints_appear_in_both_modes(self) -> None:
        hints = ("Background", "Core argument")
        for mode in ("full_detail", "highlights_first"):
            messages = build_extraction_messages(
                "prompt", ["target"], [_SAMPLE_CHUNK],
                section_hints=hints, output_mode=mode,
            )
            system_text = messages[0].content
            for hint in hints:
                assert hint in system_text, f"Hint {hint!r} missing for mode {mode!r}"
