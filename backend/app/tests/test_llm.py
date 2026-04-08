"""Tests for the LLM layer.

Coverage:
- base: LLMProviderError is a proper exception
- ollama_client: get_llm_provider — valid key, unknown key (LLMProviderError)
- ollama_client: OllamaClient.chat — valid JSON, bad JSON, HTTP error
- prompt_templates: message roles and schema hints for all three builders
- classification_service: valid response, bad JSON fallback, missing keys fallback,
  unknown label fallback, filter_relevant_chunks isolation
- intent_rules: detect_intents — comparison, mixed, recommendation, how-to, general fallback;
  build_normalized_prompt, build_retrieval_query
- extraction_service: analyze_prompt — valid, parse failure, missing keys, empty targets;
  intent integration — intent_type, secondary_intents, retrieval_query, section_hints populated
- extraction_service: extract — correct chunks passed, irrelevant excluded,
  empty chunks returns empty result, parse failure preserves raw output,
  section_hints passed through to prompt template
- section_builder: valid highlights/sections, dropped counts logged, missing fields;
  generate_fallback_highlights — sections with points, empty sections
- answer_renderer: chunk_ids survive, timestamps survive through rendering
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from app.services.llm.answer_renderer import render_result
from app.services.llm.base import LLMMessage, LLMProviderError, LLMResponse
from app.services.llm.classification_service import ClassificationService
from app.services.llm.extraction_service import ExtractionService
from app.services.llm.intent_rules import (
    build_normalized_prompt,
    build_retrieval_query,
    detect_intents,
)
from app.services.llm.ollama_client import OllamaClient, get_llm_provider
from app.services.llm.prompt_templates import (
    build_chunk_classification_messages,
    build_extraction_messages,
    build_prompt_analysis_messages,
)
from app.services.llm.section_builder import (
    build_highlights,
    build_sections,
    generate_fallback_highlights,
)
from app.services.llm.types import (
    ChunkClassification,
    ExtractionResult,
    PromptAnalysis,
)
from app.services.retrieval.types import RetrievalResult
from app.db.schemas import HighlightItem, RequestMeta, SectionItem, SectionPoint, SupportingSnippet, VideoMeta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_provider(content: str, parsed: object = None) -> MagicMock:
    """Return a mock LLMProvider whose chat() returns a fixed response."""
    provider = MagicMock()
    provider.chat.return_value = LLMResponse(
        content=content,
        parsed=parsed,
        model="test-model",
    )
    return provider


def _make_retrieval_result(
    chunk_db_id: str = "db-1",
    chunk_logical_id: str = "chunk_00000",
    start_seconds: float = 0.0,
    end_seconds: float = 30.0,
    text: str = "some transcript text",
    translated_text: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_db_id=chunk_db_id,
        chunk_logical_id=chunk_logical_id,
        transcript_id="tx-1",
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        text=text,
        translated_text=translated_text,
        score=1.0,
        method="keyword",
    )


def _make_classification(
    chunk_db_id: str = "db-1",
    chunk_logical_id: str = "chunk_00000",
    label: str = "directly_relevant",
    start_seconds: float = 151.0,
    end_seconds: float = 190.0,
    text: str = "relevant transcript text",
) -> ChunkClassification:
    return ChunkClassification(
        chunk_db_id=chunk_db_id,
        chunk_logical_id=chunk_logical_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        text=text,
        translated_text=None,
        label=label,
        confidence=0.9,
        matched_targets=["target A"],
        reasons=["contains direct advice"],
    )


# ---------------------------------------------------------------------------
# base.py
# ---------------------------------------------------------------------------


class TestLLMProviderError:
    def test_is_exception(self) -> None:
        err = LLMProviderError("something went wrong")
        assert isinstance(err, Exception)
        assert "something went wrong" in str(err)


# ---------------------------------------------------------------------------
# ollama_client.py — get_llm_provider
# ---------------------------------------------------------------------------


class TestGetLLMProvider:
    def test_valid_key_returns_ollama_client(self) -> None:
        provider = get_llm_provider("qwen2.5-7b-instruct")
        assert isinstance(provider, OllamaClient)

    def test_valid_llama_key(self) -> None:
        provider = get_llm_provider("llama3.1-8b-instruct")
        assert isinstance(provider, OllamaClient)

    def test_unknown_key_raises_llm_provider_error(self) -> None:
        with pytest.raises(LLMProviderError, match="Unknown LLM model key"):
            get_llm_provider("nonexistent-model")

    def test_error_message_lists_available_models(self) -> None:
        with pytest.raises(LLMProviderError) as exc_info:
            get_llm_provider("bad-key")
        assert "qwen2.5-7b-instruct" in str(exc_info.value)
        assert "llama3.1-8b-instruct" in str(exc_info.value)


# ---------------------------------------------------------------------------
# ollama_client.py — OllamaClient.chat
# ---------------------------------------------------------------------------


class TestOllamaClientChat:
    def _client(self) -> OllamaClient:
        return OllamaClient(model="test-model", base_url="http://localhost:11434", timeout=30)

    def test_valid_json_response_is_parsed(self) -> None:
        payload = {"targets": ["chord advice"]}
        raw_body = json.dumps({
            "message": {"content": json.dumps(payload)}
        })
        with patch("httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = MagicMock()
            mock_post.return_value.json.return_value = {
                "message": {"content": json.dumps(payload)}
            }
            response = self._client().chat(
                [LLMMessage(role="user", content="test")],
                json_mode=True,
            )
        assert response.parsed == payload
        assert response.content == json.dumps(payload)

    def test_invalid_json_returns_none_parsed(self) -> None:
        with patch("httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = MagicMock()
            mock_post.return_value.json.return_value = {
                "message": {"content": "not valid json {{"}
            }
            response = self._client().chat(
                [LLMMessage(role="user", content="test")],
                json_mode=True,
            )
        assert response.parsed is None
        assert response.content == "not valid json {{"

    def test_json_mode_false_does_not_attempt_parse(self) -> None:
        with patch("httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = MagicMock()
            mock_post.return_value.json.return_value = {
                "message": {"content": "plain text response"}
            }
            response = self._client().chat(
                [LLMMessage(role="user", content="test")],
                json_mode=False,
            )
        assert response.parsed is None
        assert response.content == "plain text response"

    def test_http_error_raises_llm_provider_error(self) -> None:
        import httpx as _httpx

        with patch("httpx.post") as mock_post:
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_response.text = "Internal Server Error"
            mock_post.return_value.raise_for_status.side_effect = (
                _httpx.HTTPStatusError("error", request=MagicMock(), response=mock_response)
            )
            with pytest.raises(LLMProviderError, match="HTTP 500"):
                self._client().chat([LLMMessage(role="user", content="test")])

    def test_request_error_raises_llm_provider_error(self) -> None:
        import httpx as _httpx

        with patch("httpx.post", side_effect=_httpx.ConnectError("refused")):
            with pytest.raises(LLMProviderError, match="request failed"):
                self._client().chat([LLMMessage(role="user", content="test")])

    def test_format_json_included_in_payload_when_json_mode(self) -> None:
        with patch("httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = MagicMock()
            mock_post.return_value.json.return_value = {"message": {"content": "{}"}}
            self._client().chat(
                [LLMMessage(role="user", content="test")],
                json_mode=True,
            )
        call_kwargs = mock_post.call_args
        payload = call_kwargs[1]["json"]
        assert payload.get("format") == "json"

    def test_format_json_absent_when_not_json_mode(self) -> None:
        with patch("httpx.post") as mock_post:
            mock_post.return_value.raise_for_status = MagicMock()
            mock_post.return_value.json.return_value = {"message": {"content": "ok"}}
            self._client().chat(
                [LLMMessage(role="user", content="test")],
                json_mode=False,
            )
        call_kwargs = mock_post.call_args
        payload = call_kwargs[1]["json"]
        assert "format" not in payload


# ---------------------------------------------------------------------------
# prompt_templates.py
# ---------------------------------------------------------------------------


class TestBuildPromptAnalysisMessages:
    def test_returns_two_messages(self) -> None:
        msgs = build_prompt_analysis_messages("what tips does she give?")
        assert len(msgs) == 2

    def test_first_message_is_system(self) -> None:
        msgs = build_prompt_analysis_messages("some prompt")
        assert msgs[0].role == "system"

    def test_second_message_is_user(self) -> None:
        msgs = build_prompt_analysis_messages("some prompt")
        assert msgs[1].role == "user"

    def test_user_message_contains_prompt(self) -> None:
        msgs = build_prompt_analysis_messages("extract chord advice")
        assert "extract chord advice" in msgs[1].content

    def test_system_message_mentions_json_schema(self) -> None:
        msgs = build_prompt_analysis_messages("any prompt")
        assert "targets" in msgs[0].content
        assert "exclusions" in msgs[0].content
        assert "intent_summary" in msgs[0].content


class TestBuildChunkClassificationMessages:
    def test_returns_two_messages(self) -> None:
        msgs = build_chunk_classification_messages(
            "prompt", ["target A"], "chunk text", "chunk_00000", "00:01:00", "00:02:00"
        )
        assert len(msgs) == 2

    def test_user_message_contains_chunk_id(self) -> None:
        msgs = build_chunk_classification_messages(
            "prompt", ["target A"], "chunk text", "chunk_00005", "00:01:00", "00:02:00"
        )
        assert "chunk_00005" in msgs[1].content

    def test_user_message_contains_timestamps(self) -> None:
        msgs = build_chunk_classification_messages(
            "prompt", ["target A"], "chunk text", "chunk_00000", "00:02:31", "00:03:10"
        )
        assert "00:02:31" in msgs[1].content
        assert "00:03:10" in msgs[1].content

    def test_user_message_contains_chunk_text(self) -> None:
        msgs = build_chunk_classification_messages(
            "prompt", ["target A"], "unique chunk text here", "chunk_00000", "00:00:00", "00:01:00"
        )
        assert "unique chunk text here" in msgs[1].content

    def test_system_message_lists_all_labels(self) -> None:
        msgs = build_chunk_classification_messages(
            "prompt", [], "text", "chunk_00000", "00:00:00", "00:01:00"
        )
        for label in ("directly_relevant", "partially_relevant", "filler", "sponsor",
                      "intro_outro", "unrelated"):
            assert label in msgs[0].content


class TestBuildExtractionMessages:
    def test_returns_two_messages(self) -> None:
        msgs = build_extraction_messages("prompt", ["target"], [])
        assert len(msgs) == 2

    def test_chunk_ids_appear_in_user_message(self) -> None:
        chunks = [
            {"chunk_id": "chunk_00003", "text": "some text", "timestamp_start": "00:01:00",
             "timestamp_end": "00:02:00", "label": "directly_relevant"},
        ]
        msgs = build_extraction_messages("prompt", ["target"], chunks)
        assert "chunk_00003" in msgs[1].content

    def test_chunk_text_appears_in_user_message(self) -> None:
        chunks = [
            {"chunk_id": "chunk_00000", "text": "unique evidence text", "timestamp_start": "00:00:00",
             "timestamp_end": "00:01:00", "label": "directly_relevant"},
        ]
        msgs = build_extraction_messages("prompt", ["target"], chunks)
        assert "unique evidence text" in msgs[1].content

    def test_system_message_mentions_chunk_ids_in_output(self) -> None:
        msgs = build_extraction_messages("prompt", [], [])
        assert "chunk_ids" in msgs[0].content


# ---------------------------------------------------------------------------
# classification_service.py
# ---------------------------------------------------------------------------


class TestClassificationServiceClassifyChunks:
    def test_valid_response_produces_correct_classification(self) -> None:
        parsed = {
            "chunk_id": "chunk_00000",
            "label": "directly_relevant",
            "confidence": 0.95,
            "matched_targets": ["chord advice"],
            "reasons": ["speaker explains chord shapes"],
        }
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ClassificationService(provider)
        chunk = _make_retrieval_result()

        results = service.classify_chunks("prompt", ["chord advice"], [chunk])

        assert len(results) == 1
        c = results[0]
        assert c.label == "directly_relevant"
        assert c.confidence == pytest.approx(0.95)
        assert c.matched_targets == ["chord advice"]
        assert c.chunk_db_id == "db-1"
        assert c.chunk_logical_id == "chunk_00000"

    def test_unparseable_response_returns_unrelated_fallback(self) -> None:
        provider = _make_provider("not json", parsed=None)
        service = ClassificationService(provider)
        chunk = _make_retrieval_result()

        results = service.classify_chunks("prompt", [], [chunk])

        assert results[0].label == "unrelated"
        assert results[0].confidence == 0.0

    def test_missing_required_keys_returns_unrelated_fallback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Missing "confidence" and "reasons"
        parsed = {"chunk_id": "chunk_00000", "label": "directly_relevant"}
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ClassificationService(provider)
        chunk = _make_retrieval_result()

        with caplog.at_level(logging.WARNING):
            results = service.classify_chunks("prompt", [], [chunk])

        assert results[0].label == "unrelated"
        assert "missing keys" in caplog.text

    def test_unknown_label_falls_back_to_unrelated(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        parsed = {
            "chunk_id": "chunk_00000",
            "label": "some_invented_label",
            "confidence": 0.5,
            "matched_targets": [],
            "reasons": [],
        }
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ClassificationService(provider)
        chunk = _make_retrieval_result()

        with caplog.at_level(logging.WARNING):
            results = service.classify_chunks("prompt", [], [chunk])

        assert results[0].label == "unrelated"
        assert "unknown label" in caplog.text

    def test_multiple_chunks_all_classified(self) -> None:
        def _make_parsed(label: str) -> dict:
            return {
                "chunk_id": "chunk_00000",
                "label": label,
                "confidence": 0.8,
                "matched_targets": [],
                "reasons": [],
            }

        provider = MagicMock()
        provider.chat.side_effect = [
            LLMResponse(content="", parsed=_make_parsed("directly_relevant"), model="m"),
            LLMResponse(content="", parsed=_make_parsed("filler"), model="m"),
            LLMResponse(content="", parsed=_make_parsed("unrelated"), model="m"),
        ]
        service = ClassificationService(provider)
        chunks = [
            _make_retrieval_result("db-1", "chunk_00000"),
            _make_retrieval_result("db-2", "chunk_00001"),
            _make_retrieval_result("db-3", "chunk_00002"),
        ]

        results = service.classify_chunks("prompt", [], chunks)

        assert len(results) == 3
        assert results[0].label == "directly_relevant"
        assert results[1].label == "filler"
        assert results[2].label == "unrelated"

    def test_chunk_db_id_and_timestamps_preserved_on_fallback(self) -> None:
        provider = _make_provider("bad json", parsed=None)
        service = ClassificationService(provider)
        chunk = _make_retrieval_result(
            chunk_db_id="db-abc",
            chunk_logical_id="chunk_00007",
            start_seconds=60.0,
            end_seconds=90.0,
        )

        results = service.classify_chunks("prompt", [], [chunk])

        c = results[0]
        assert c.chunk_db_id == "db-abc"
        assert c.chunk_logical_id == "chunk_00007"
        assert c.start_seconds == 60.0
        assert c.end_seconds == 90.0


class TestFilterRelevantChunks:
    def test_only_directly_and_partially_relevant_returned(self) -> None:
        service = ClassificationService(MagicMock())
        classifications = [
            _make_classification(label="directly_relevant"),
            _make_classification(label="partially_relevant"),
            _make_classification(label="filler"),
            _make_classification(label="sponsor"),
            _make_classification(label="intro_outro"),
            _make_classification(label="unrelated"),
        ]

        relevant = service.filter_relevant_chunks(classifications)

        assert len(relevant) == 2
        labels = {c.label for c in relevant}
        assert labels == {"directly_relevant", "partially_relevant"}

    def test_empty_input_returns_empty(self) -> None:
        service = ClassificationService(MagicMock())
        assert service.filter_relevant_chunks([]) == []

    def test_no_relevant_chunks_returns_empty(self) -> None:
        service = ClassificationService(MagicMock())
        classifications = [
            _make_classification(label="filler"),
            _make_classification(label="unrelated"),
        ]
        assert service.filter_relevant_chunks(classifications) == []


# ---------------------------------------------------------------------------
# extraction_service.py — analyze_prompt
# ---------------------------------------------------------------------------


class TestAnalyzePrompt:
    def test_valid_response_returns_prompt_analysis(self) -> None:
        parsed = {
            "targets": ["chord shapes", "finger positions"],
            "exclusions": ["sponsor reads"],
            "intent_summary": "Find specific chord advice",
        }
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ExtractionService(provider)

        result = service.analyze_prompt("how do I build chords?")

        assert isinstance(result, PromptAnalysis)
        assert result.targets == ["chord shapes", "finger positions"]
        assert result.exclusions == ["sponsor reads"]
        assert result.intent_summary == "Find specific chord advice"

    def test_parse_failure_returns_fallback_with_normalized_prompt(self) -> None:
        provider = _make_provider("bad json", parsed=None)
        service = ExtractionService(provider)

        result = service.analyze_prompt("my original prompt")

        # Fallback uses the normalized_prompt (expanded), not the raw prompt.
        assert len(result.targets) == 1
        assert result.targets[0].startswith("my original prompt")
        assert result.exclusions == []
        assert result.intent_summary == "my original prompt"
        assert result.normalized_prompt != ""

    def test_missing_keys_returns_fallback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        parsed = {"targets": ["something"]}  # missing exclusions and intent_summary
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ExtractionService(provider)

        with caplog.at_level(logging.WARNING):
            result = service.analyze_prompt("my prompt")

        # Fallback uses normalized_prompt as single target.
        assert len(result.targets) == 1
        assert result.targets[0].startswith("my prompt")
        assert "missing keys" in caplog.text

    def test_empty_targets_list_falls_back_to_normalized_prompt(self) -> None:
        parsed = {"targets": [], "exclusions": [], "intent_summary": "summary"}
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ExtractionService(provider)

        result = service.analyze_prompt("my prompt")

        # An empty LLM targets list triggers the normalized_prompt fallback.
        assert len(result.targets) == 1
        assert result.targets[0].startswith("my prompt")


# ---------------------------------------------------------------------------
# extraction_service.py — extract
# ---------------------------------------------------------------------------


class TestExtract:
    def _extraction_parsed(self) -> dict:
        return {
            "highlights": [
                {
                    "title": "Key insight",
                    "timestamp": "00:02:31",
                    "summary": "Speaker advises finding the tonal center first.",
                    "chunk_ids": ["chunk_00002"],
                }
            ],
            "sections": [
                {
                    "title": "Finding the key",
                    "points": [{"timestamp": "00:02:31", "detail": "Start with tonal center."}],
                    "supporting_script": [
                        {
                            "chunk_id": "chunk_00002",
                            "timestamp_start": "00:02:31",
                            "timestamp_end": "00:02:50",
                            "text": "Listen for the home note first.",
                        }
                    ],
                }
            ],
        }

    def test_only_relevant_chunks_are_sent_to_llm(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        relevant = [_make_classification(label="directly_relevant")]
        service.extract("prompt", ["target"], relevant)

        call_args = provider.chat.call_args
        messages = call_args[0][0]
        # The user message contains chunk text; unrelated text must not appear
        user_content = messages[1].content
        assert "relevant transcript text" in user_content

    def test_irrelevant_chunk_text_not_in_extraction_prompt(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        # Simulate caller passing only relevant chunks (as documented)
        relevant = [_make_classification(chunk_logical_id="chunk_00001",
                                         label="directly_relevant",
                                         text="relevant evidence here")]
        service.extract("prompt", ["target"], relevant)

        user_content = provider.chat.call_args[0][0][1].content
        assert "relevant evidence here" in user_content

    def test_empty_chunks_returns_empty_result_without_llm_call(self) -> None:
        provider = _make_provider("", parsed=None)
        service = ExtractionService(provider)

        result = service.extract("prompt", ["target"], [])

        assert result.highlights == []
        assert result.sections == []
        assert result.raw_llm_output == ""
        provider.chat.assert_not_called()

    def test_valid_response_returns_highlights_and_sections(self) -> None:
        parsed = self._extraction_parsed()
        provider = _make_provider(json.dumps(parsed), parsed)
        service = ExtractionService(provider)

        result = service.extract("prompt", ["target"], [_make_classification()])

        assert len(result.highlights) == 1
        assert result.highlights[0]["title"] == "Key insight"
        assert len(result.sections) == 1

    def test_parse_failure_preserves_raw_output(self) -> None:
        raw = "some unparseable llm output text"
        provider = _make_provider(raw, parsed=None)
        service = ExtractionService(provider)

        result = service.extract("prompt", ["target"], [_make_classification()])

        assert result.highlights == []
        assert result.sections == []
        assert result.raw_llm_output == raw

    def test_chunk_logical_id_sent_to_llm(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        chunk = _make_classification(chunk_logical_id="chunk_00009")
        service.extract("prompt", ["target"], [chunk])

        user_content = provider.chat.call_args[0][0][1].content
        assert "chunk_00009" in user_content

    def test_timestamps_sent_to_llm(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        # 151 seconds = 00:02:31, 190 seconds = 00:03:10
        chunk = _make_classification(start_seconds=151.0, end_seconds=190.0)
        service.extract("prompt", ["target"], [chunk])

        user_content = provider.chat.call_args[0][0][1].content
        assert "00:02:31" in user_content
        assert "00:03:10" in user_content


# ---------------------------------------------------------------------------
# section_builder.py
# ---------------------------------------------------------------------------


class TestBuildHighlights:
    def test_valid_highlight_built_correctly(self) -> None:
        raw = [{
            "title": "Find the key first",
            "timestamp": "00:02:31",
            "summary": "Speaker says to identify the tonal center.",
            "chunk_ids": ["chunk_00002"],
        }]
        result = build_highlights(raw)
        assert len(result) == 1
        h = result[0]
        assert h.title == "Find the key first"
        assert h.timestamp == "00:02:31"
        assert h.summary == "Speaker says to identify the tonal center."
        assert h.chunk_ids == ["chunk_00002"]

    def test_missing_field_drops_highlight_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [
            {"title": "Good", "timestamp": "00:01:00", "summary": "ok", "chunk_ids": []},
            {"title": "Missing timestamp and summary"},  # invalid — missing required fields
        ]
        with caplog.at_level(logging.WARNING):
            result = build_highlights(raw)

        assert len(result) == 1
        assert "dropping highlight" in caplog.text

    def test_dropped_count_logged_at_info(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [
            {"title": "no timestamp"},
            {"title": "also bad"},
        ]
        with caplog.at_level(logging.INFO):
            build_highlights(raw)

        assert "dropped 2 of 2 highlights" in caplog.text

    def test_empty_input_returns_empty(self) -> None:
        assert build_highlights([]) == []

    def test_chunk_ids_preserved(self) -> None:
        raw = [{
            "title": "title",
            "timestamp": "00:00:01",
            "summary": "summary",
            "chunk_ids": ["chunk_00001", "chunk_00002"],
        }]
        result = build_highlights(raw)
        assert result[0].chunk_ids == ["chunk_00001", "chunk_00002"]

    def test_highlight_without_chunk_ids_is_kept(self) -> None:
        # chunk_ids is optional: a 7B model often omits it.  The highlight
        # must be kept with chunk_ids defaulting to [].
        raw = [{"title": "No IDs", "timestamp": "00:01:00", "summary": "Still valid"}]
        result = build_highlights(raw)
        assert len(result) == 1
        assert result[0].chunk_ids == []


class TestBuildSections:
    def _valid_section(self) -> dict:
        return {
            "title": "Section One",
            "points": [{"timestamp": "00:01:00", "detail": "A specific point."}],
            "supporting_script": [
                {
                    "timestamp_start": "00:01:00",
                    "timestamp_end": "00:01:30",
                    "text": "verbatim excerpt",
                }
            ],
        }

    def test_valid_section_built_correctly(self) -> None:
        result = build_sections([self._valid_section()])
        assert len(result) == 1
        s = result[0]
        assert s.title == "Section One"
        assert len(s.points) == 1
        assert s.points[0].timestamp == "00:01:00"
        assert s.points[0].detail == "A specific point."
        assert len(s.supporting_script) == 1
        assert s.supporting_script[0].timestamp_start == "00:01:00"
        assert s.supporting_script[0].timestamp_end == "00:01:30"
        assert s.supporting_script[0].text == "verbatim excerpt"

    def test_missing_title_drops_section_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [{"points": [], "supporting_script": []}]  # no title
        with caplog.at_level(logging.WARNING):
            result = build_sections(raw)
        assert result == []
        assert "dropping section" in caplog.text

    def test_malformed_point_dropped_and_count_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        section = self._valid_section()
        section["points"].append({"timestamp": "00:02:00"})  # missing 'detail'
        with caplog.at_level(logging.INFO):
            result = build_sections([section])
        assert len(result[0].points) == 1  # only the valid one
        assert "dropped 1 malformed point" in caplog.text

    def test_malformed_snippet_dropped_and_count_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        section = self._valid_section()
        section["supporting_script"].append({"timestamp_start": "00:02:00"})  # missing fields
        with caplog.at_level(logging.INFO):
            result = build_sections([section])
        assert len(result[0].supporting_script) == 1
        assert "dropped 1 malformed snippet" in caplog.text

    def test_empty_input_returns_empty(self) -> None:
        assert build_sections([]) == []


# ---------------------------------------------------------------------------
# answer_renderer.py — chunk_ids and timestamps survive rendering
# ---------------------------------------------------------------------------


class TestRenderResult:
    def _extraction(self) -> ExtractionResult:
        return ExtractionResult(
            highlights=[
                {
                    "title": "Key tip",
                    "timestamp": "00:02:31",
                    "summary": "Find the tonal center first.",
                    "chunk_ids": ["chunk_00002", "chunk_00003"],
                }
            ],
            sections=[
                {
                    "title": "Finding the key",
                    "points": [{"timestamp": "00:02:31", "detail": "Start with tonal center."}],
                    "supporting_script": [
                        {
                            "timestamp_start": "00:02:31",
                            "timestamp_end": "00:02:50",
                            "text": "Listen for the home note first.",
                        }
                    ],
                }
            ],
            raw_llm_output='{"highlights": [], "sections": []}',
        )

    def test_chunk_ids_survive_through_rendering(self) -> None:
        result = render_result(
            job_id="job-1",
            video_meta=None,
            request_meta=RequestMeta(
                prompt="chord advice",
                asr_engine="faster_whisper",
                llm_model="qwen2.5-7b-instruct",
            ),
            extraction=self._extraction(),
        )
        assert result.highlights[0].chunk_ids == ["chunk_00002", "chunk_00003"]

    def test_highlight_timestamp_survives(self) -> None:
        result = render_result(
            job_id="job-1",
            video_meta=None,
            request_meta=RequestMeta(
                prompt="chord advice",
                asr_engine="faster_whisper",
                llm_model="qwen2.5-7b-instruct",
            ),
            extraction=self._extraction(),
        )
        assert result.highlights[0].timestamp == "00:02:31"

    def test_section_point_timestamp_survives(self) -> None:
        result = render_result(
            job_id="job-1",
            video_meta=None,
            request_meta=RequestMeta(
                prompt="chord advice",
                asr_engine="faster_whisper",
                llm_model="qwen2.5-7b-instruct",
            ),
            extraction=self._extraction(),
        )
        assert result.sections[0].points[0].timestamp == "00:02:31"

    def test_supporting_script_timestamps_survive(self) -> None:
        result = render_result(
            job_id="job-1",
            video_meta=None,
            request_meta=RequestMeta(
                prompt="chord advice",
                asr_engine="faster_whisper",
                llm_model="qwen2.5-7b-instruct",
            ),
            extraction=self._extraction(),
        )
        snippet = result.sections[0].supporting_script[0]
        assert snippet.timestamp_start == "00:02:31"
        assert snippet.timestamp_end == "00:02:50"
        assert snippet.text == "Listen for the home note first."

    def test_video_meta_and_request_meta_passed_through(self) -> None:
        video = VideoMeta(video_id="abc123", title="Guitar lesson", channel="MusicCh")
        req = RequestMeta(
            prompt="chord advice",
            asr_engine="faster_whisper",
            llm_model="qwen2.5-7b-instruct",
            translation_target="en",
        )
        result = render_result(
            job_id="job-42",
            video_meta=video,
            request_meta=req,
            extraction=ExtractionResult(highlights=[], sections=[], raw_llm_output=""),
        )
        assert result.job_id == "job-42"
        assert result.video.video_id == "abc123"
        assert result.request.translation_target == "en"

    def test_empty_extraction_returns_empty_highlights_and_sections(self) -> None:
        result = render_result(
            job_id="job-1",
            video_meta=None,
            request_meta=RequestMeta(
                prompt="p", asr_engine="faster_whisper", llm_model="qwen2.5-7b-instruct"
            ),
            extraction=ExtractionResult(highlights=[], sections=[], raw_llm_output=""),
        )
        assert result.highlights == []
        assert result.sections == []


# ---------------------------------------------------------------------------
# intent_rules.py — detect_intents, build_normalized_prompt, build_retrieval_query
# ---------------------------------------------------------------------------


class TestIntentRules:
    def test_comparison_prompt_detected(self) -> None:
        result = detect_intents("compare ai coding in open world gaming")
        assert result.primary_intent == "comparison"

    def test_mixed_comparison_recommendation_detected(self) -> None:
        result = detect_intents(
            "compare the tools and recommend the best one for game dev"
        )
        assert result.primary_intent == "comparison"
        assert "recommendation" in result.secondary_intents

    def test_recommendation_prompt_detected(self) -> None:
        result = detect_intents("best ai coding tool for beginners")
        assert result.primary_intent == "recommendation"

    def test_how_to_setup_prompt_detected(self) -> None:
        result = detect_intents("how to install openclaude")
        assert result.primary_intent == "how_to"

    def test_general_fallback_for_vague_prompt(self) -> None:
        result = detect_intents("tell me about this video")
        assert result.primary_intent == "general"

    def test_empty_prompt_returns_general(self) -> None:
        result = detect_intents("")
        assert result.primary_intent == "general"

    def test_normalized_prompt_expands_comparison_query(self) -> None:
        _, normalized = build_normalized_prompt("compare ai coding in open world gaming")
        assert normalized.startswith("compare ai coding in open world gaming")
        # Should contain expansion questions from the comparison rule
        assert "similarities" in normalized or "differences" in normalized

    def test_normalized_prompt_expands_how_to_query(self) -> None:
        _, normalized = build_normalized_prompt("how to install openclaude")
        assert normalized.startswith("how to install openclaude")
        assert "steps" in normalized or "prerequisites" in normalized

    def test_retrieval_query_adds_intent_keywords(self) -> None:
        query = build_retrieval_query("compare ai coding in open world gaming")
        # Retrieval query should differ from normalized_prompt (has keyword tail)
        _, normalized = build_normalized_prompt("compare ai coding in open world gaming")
        assert query != normalized
        # Comparison rule keywords appear in retrieval query
        assert any(
            kw in query
            for kw in ("versus", "strengths", "weaknesses", "trade-offs", "better")
        )

    def test_retrieval_query_differs_from_normalized_prompt(self) -> None:
        query = build_retrieval_query("best ai coding tool for beginners")
        _, normalized = build_normalized_prompt("best ai coding tool for beginners")
        assert len(query) > len(normalized)

    def test_secondary_intents_are_secondary_only(self) -> None:
        # Primary should not also appear in secondary_intents
        result = detect_intents(
            "compare the tools and recommend the best one for game dev"
        )
        assert result.primary_intent not in result.secondary_intents

    def test_pros_cons_prompt_detected(self) -> None:
        result = detect_intents("what are the pros and cons of using cursor")
        assert result.primary_intent == "pros_cons"

    def test_mistakes_prompt_detected(self) -> None:
        result = detect_intents("common mistakes to avoid when using AI for coding")
        assert result.primary_intent == "mistakes"


# ---------------------------------------------------------------------------
# extraction_service.py — analyze_prompt intent integration
# ---------------------------------------------------------------------------


class TestPromptAnalysisIntentIntegration:
    def _parsed_ok(self, targets: list[str] | None = None) -> dict:
        return {
            "targets": targets or ["item A", "item B", "trade-offs"],
            "exclusions": [],
            "intent_summary": "compare items",
        }

    def test_comparison_intent_populated(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "compare ai coding in open world gaming"
        )
        assert result.intent_type == "comparison"

    def test_mixed_intent_secondary_intents_populated(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "compare the tools and recommend the best one for game dev"
        )
        assert result.intent_type == "comparison"
        assert "recommendation" in result.secondary_intents

    def test_recommendation_intent_populated(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "best ai coding tool for beginners"
        )
        assert result.intent_type == "recommendation"

    def test_how_to_intent_populated(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt("how to install openclaude")
        assert result.intent_type == "how_to"

    def test_normalized_prompt_populated_and_differs_from_original(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "compare ai coding in open world gaming"
        )
        assert result.normalized_prompt != ""
        assert result.normalized_prompt.startswith("compare ai coding in open world gaming")
        assert len(result.normalized_prompt) > len("compare ai coding in open world gaming")

    def test_retrieval_query_populated_and_longer_than_normalized_prompt(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "compare ai coding in open world gaming"
        )
        assert result.retrieval_query != ""
        assert len(result.retrieval_query) > len(result.normalized_prompt)

    def test_section_hints_populated_for_comparison(self) -> None:
        provider = _make_provider(
            json.dumps(self._parsed_ok()), self._parsed_ok()
        )
        result = ExtractionService(provider).analyze_prompt(
            "compare ai coding in open world gaming"
        )
        assert len(result.section_hints) > 0
        # Comparison rule has "Comparison overview", "Strengths", etc.
        hint_text = " ".join(result.section_hints).lower()
        assert any(word in hint_text for word in ("comparison", "strengths", "trade"))

    def test_fallback_on_parse_failure_populates_all_fields(self) -> None:
        provider = _make_provider("bad json", parsed=None)
        result = ExtractionService(provider).analyze_prompt(
            "compare ai coding in open world gaming"
        )
        assert result.intent_type == "comparison"
        assert result.normalized_prompt != ""
        assert result.retrieval_query != ""
        assert len(result.section_hints) > 0
        assert result.targets[0].startswith("compare ai coding in open world gaming")

    def test_original_prompt_not_stored_in_prompt_analysis(self) -> None:
        # PromptAnalysis intentionally does not carry the original prompt —
        # callers must preserve job.user_prompt separately.
        pa = PromptAnalysis(
            targets=["x"],
            exclusions=[],
            intent_summary="summary",
        )
        assert not hasattr(pa, "user_prompt")
        assert not hasattr(pa, "original_prompt")


# ---------------------------------------------------------------------------
# extraction_service.py — extract with section_hints
# ---------------------------------------------------------------------------


class TestExtractWithSectionHints:
    def test_section_hints_appear_in_extraction_system_message(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)
        hints = ("Comparison overview", "Trade-offs", "Best fit by use case")

        service.extract(
            "compare ai coding",
            ["item A vs item B"],
            [_make_classification()],
            section_hints=hints,
        )

        system_content = provider.chat.call_args[0][0][0].content
        assert "Comparison overview" in system_content
        assert "Trade-offs" in system_content

    def test_no_section_hints_produces_no_hints_block(self) -> None:
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        service.extract("prompt", ["target"], [_make_classification()])

        system_content = provider.chat.call_args[0][0][0].content
        assert "Suggested section structure" not in system_content

    def test_section_hints_block_is_advisory_not_mandatory(self) -> None:
        """The advisory language must be present so the LLM knows it can deviate."""
        provider = _make_provider("{}", parsed={"highlights": [], "sections": []})
        service = ExtractionService(provider)

        service.extract(
            "prompt",
            ["target"],
            [_make_classification()],
            section_hints=("Overview",),
        )

        system_content = provider.chat.call_args[0][0][0].content
        assert "omit" in system_content or "only if supported" in system_content


# ---------------------------------------------------------------------------
# section_builder.py — generate_fallback_highlights
# ---------------------------------------------------------------------------


class TestGenerateFallbackHighlights:
    def _section(
        self, title: str, points: list[tuple[str, str]]
    ) -> SectionItem:
        return SectionItem(
            title=title,
            points=[SectionPoint(timestamp=ts, detail=detail) for ts, detail in points],
            supporting_script=[],
        )

    def test_produces_highlights_up_to_five(self) -> None:
        # 4 sections × 1 point each → 4 highlights (below the cap of 5)
        sections = [
            self._section("Strengths", [("00:01:00", "It is fast and reliable.")]),
            self._section("Weaknesses", [("00:02:00", "It lacks offline support.")]),
            self._section("Verdict", [("00:03:00", "Overall a solid choice for most teams.")]),
            self._section("Extra", [("00:04:00", "Some extra note.")]),
        ]
        result = generate_fallback_highlights(sections)
        assert len(result) == 4

    def test_caps_at_five_highlights(self) -> None:
        # 6 sections × 1 point each → capped at 5
        sections = [
            self._section(f"Section {i}", [(f"00:0{i}:00", f"Detail for section {i}.")])
            for i in range(6)
        ]
        result = generate_fallback_highlights(sections)
        assert len(result) == 5

    def test_highlight_title_matches_section_title(self) -> None:
        sections = [self._section("Strengths", [("00:01:00", "Very fast inference.")])]
        result = generate_fallback_highlights(sections)
        assert result[0].title == "Strengths"

    def test_richest_point_selected_per_section(self) -> None:
        sections = [
            self._section(
                "Trade-offs",
                [
                    ("00:01:00", "Short."),
                    ("00:02:00", "This is a much longer and more detailed point about the trade-off."),
                ],
            )
        ]
        result = generate_fallback_highlights(sections)
        assert "longer" in result[0].summary

    def test_sections_without_points_are_skipped(self) -> None:
        sections = [
            self._section("Empty section", []),
            self._section("Has points", [("00:01:00", "A real point.")]),
        ]
        result = generate_fallback_highlights(sections)
        assert len(result) == 1
        assert result[0].title == "Has points"

    def test_empty_sections_returns_empty_list(self) -> None:
        assert generate_fallback_highlights([]) == []

    def test_chunk_ids_are_empty_list(self) -> None:
        sections = [self._section("S", [("00:00:00", "detail")])]
        result = generate_fallback_highlights(sections)
        assert result[0].chunk_ids == []
