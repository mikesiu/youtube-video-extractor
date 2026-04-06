"""Integration-style tests for the worker pipeline.

All external I/O (yt-dlp, ffmpeg, Ollama, ASR) is mocked.  Tests use a
real in-memory SQLite database (via db_session_factory from conftest.py) so
that the full DB write path is exercised without any side effects.

Patch targets use the canonical import path inside worker_tasks.py, not the
origin module, to guarantee the mocks intercept the calls the worker actually
makes.
"""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.db.models import Job, Result, Video
from app.services.asr.base import TranscriptSegment
from app.services.jobs.worker_tasks import TranscriptFetchError, run_extraction_job
from app.services.llm.base import LLMResponse
from app.services.llm.types import ChunkClassification, ExtractionResult, PromptAnalysis
from app.services.youtube.caption_service import CaptionSegment
from app.services.youtube.metadata_service import VideoMetadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MODULE = "app.services.jobs.worker_tasks"


def _make_metadata() -> VideoMetadata:
    return VideoMetadata(
        video_id="testid1234x",
        title="Test Video",
        channel_name="Test Channel",
        duration_seconds=120,
        thumbnail_url=None,
        published_at=datetime(2024, 1, 1),
    )


def _make_captions() -> list[CaptionSegment]:
    return [
        CaptionSegment(
            segment_id="seg_00000",
            start=0.0,
            end=5.0,
            text="Here is some practical advice for you.",
            language="en",
        ),
        CaptionSegment(
            segment_id="seg_00001",
            start=5.0,
            end=10.0,
            text="Another useful tip you should know.",
            language="en",
        ),
    ]


def _make_asr_segments() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(
            segment_id="seg_00000",
            start=0.0,
            end=5.0,
            text="Here is some practical advice.",
            language="en",
            speaker=None,
            source="faster_whisper",
        ),
    ]


def _llm_analyze_response() -> LLMResponse:
    payload = {
        "targets": ["practical advice"],
        "exclusions": [],
        "intent_summary": "Extract practical advice",
    }
    import json
    return LLMResponse(content=json.dumps(payload), parsed=payload, model="test")


def _llm_classify_response() -> LLMResponse:
    payload = {
        "chunk_id": "chunk_00000",
        "label": "directly_relevant",
        "confidence": 0.9,
        "matched_targets": ["practical advice"],
        "reasons": ["chunk discusses advice"],
    }
    import json
    return LLMResponse(content=json.dumps(payload), parsed=payload, model="test")


def _llm_extract_response() -> LLMResponse:
    payload = {
        "highlights": [
            {
                "title": "Key advice",
                "timestamp": "00:00",
                "summary": "Practical tips were given.",
                "chunk_ids": ["chunk_00000"],
            }
        ],
        "sections": [],
    }
    import json
    return LLMResponse(content=json.dumps(payload), parsed=payload, model="test")


def _make_mock_llm_provider() -> MagicMock:
    """Return a mock LLMProvider whose chat() responds in pipeline call order:
    analyze_prompt → classify_chunks (one call per chunk) → extract.
    """
    provider = MagicMock()
    provider.chat.side_effect = [
        _llm_analyze_response(),
        _llm_classify_response(),   # one chunk → one classify call
        _llm_extract_response(),
    ]
    return provider


def _seed_job(db_factory, job_id: str, source_mode: str) -> None:
    session = db_factory()
    video = Video(
        id="vid-1",
        video_id="testid1234x",
        source_url="https://www.youtube.com/watch?v=testid1234x",
    )
    job = Job(
        id=job_id,
        video_id="vid-1",
        user_prompt="Extract practical advice",
        status="pending",
        transcript_source_mode=source_mode,
        asr_engine="faster_whisper",
        llm_model="qwen2.5-7b-instruct",
        output_mode="highlights_first",
        noise_filter_level="medium",
        show_evidence=True,
        preserve_original_transcript=True,
    )
    session.add(video)
    session.add(job)
    session.commit()
    session.close()


def _assert_job(db_factory, job_id: str) -> Job:
    session = db_factory()
    job = session.query(Job).filter(Job.id == job_id).first()
    session.expunge(job)
    session.close()
    return job


def _assert_result(db_factory, job_id: str) -> Result | None:
    session = db_factory()
    result = session.query(Result).filter(Result.job_id == job_id).first()
    if result is not None:
        session.expunge(result)
    session.close()
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHappyPathYoutubeCaptions:
    def test_job_completes_with_youtube_captions(self, db_session_factory):
        _seed_job(db_session_factory, "job-1", "youtube_captions")

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=_make_captions()),
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-1")

        job = _assert_job(db_session_factory, "job-1")
        assert job.status == "completed"
        assert job.stage == "persisting_result"
        assert job.progress_pct == 100
        assert job.error_message is None

    def test_result_row_is_created(self, db_session_factory):
        _seed_job(db_session_factory, "job-2", "youtube_captions")

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=_make_captions()),
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-2")

        result = _assert_result(db_session_factory, "job-2")
        assert result is not None
        assert result.highlights_json is not None
        assert result.result_json is not None


class TestAutoTranscriptMode:
    def test_auto_mode_uses_captions_when_available(self, db_session_factory):
        _seed_job(db_session_factory, "job-3", "auto")

        mock_fetch_captions = MagicMock(return_value=_make_captions())

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", mock_fetch_captions),
            patch(f"{_MODULE}.download_audio") as mock_download,
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-3")

        # Captions available → audio download must NOT be triggered
        mock_download.assert_not_called()
        job = _assert_job(db_session_factory, "job-3")
        assert job.status == "completed"

    def test_auto_mode_falls_back_to_asr_when_no_captions(self, db_session_factory):
        _seed_job(db_session_factory, "job-4", "auto")

        mock_asr_provider = MagicMock()
        mock_asr_provider.transcribe.return_value = _make_asr_segments()

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=[]),  # no captions
            patch(f"{_MODULE}.download_audio", return_value=Path("/tmp/fake.wav")),
            patch(f"{_MODULE}.get_asr_provider", return_value=mock_asr_provider),
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-4")

        mock_asr_provider.transcribe.assert_called_once()
        job = _assert_job(db_session_factory, "job-4")
        assert job.status == "completed"


class TestForcedCaptionsWithNoCaption:
    def test_forced_captions_mode_fails_when_no_captions(self, db_session_factory):
        """youtube_captions mode must fail hard — no silent fallback to ASR."""
        _seed_job(db_session_factory, "job-5", "youtube_captions")

        mock_download = MagicMock()
        mock_asr = MagicMock()

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=[]),  # no captions
            patch(f"{_MODULE}.download_audio", mock_download),
            patch(f"{_MODULE}.get_asr_provider", mock_asr),
            pytest.raises(TranscriptFetchError),
        ):
            run_extraction_job("job-5")

        # ASR and audio download must never be invoked
        mock_download.assert_not_called()
        mock_asr.assert_not_called()

        job = _assert_job(db_session_factory, "job-5")
        assert job.status == "failed"
        assert job.error_message is not None
        assert "no captions" in job.error_message.lower()


class TestMetadataFailure:
    def test_metadata_failure_marks_job_failed(self, db_session_factory):
        _seed_job(db_session_factory, "job-6", "youtube_captions")

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(
                f"{_MODULE}.fetch_metadata",
                side_effect=RuntimeError("yt-dlp network error"),
            ),
            pytest.raises(RuntimeError, match="yt-dlp network error"),
        ):
            run_extraction_job("job-6")

        job = _assert_job(db_session_factory, "job-6")
        assert job.status == "failed"
        assert "yt-dlp network error" in job.error_message
        assert job.progress_pct < 100


class TestOriginalPromptPreservedInResult:
    """The result envelope must always store job.user_prompt, not the
    normalized/expanded internal query used for retrieval and classification."""

    def test_original_prompt_in_result_envelope(self, db_session_factory):
        _seed_job(db_session_factory, "job-7", "youtube_captions")

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=_make_captions()),
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-7")

        import json as _json
        result = _assert_result(db_session_factory, "job-7")
        assert result is not None
        envelope = _json.loads(result.result_json)
        # The display prompt must be the original user_prompt, not the expanded version.
        assert envelope["request"]["prompt"] == "Extract practical advice"

    def test_normalized_prompt_not_leaked_to_result(self, db_session_factory):
        _seed_job(db_session_factory, "job-8", "youtube_captions")

        with (
            patch(f"{_MODULE}.SessionLocal", db_session_factory),
            patch(f"{_MODULE}.fetch_metadata", return_value=_make_metadata()),
            patch(f"{_MODULE}.fetch_captions", return_value=_make_captions()),
            patch(f"{_MODULE}.get_llm_provider", return_value=_make_mock_llm_provider()),
        ):
            run_extraction_job("job-8")

        import json as _json
        result = _assert_result(db_session_factory, "job-8")
        envelope = _json.loads(result.result_json)
        # Normalized prompt contains " — Specifically:" — must never appear in the envelope.
        assert " — Specifically:" not in envelope["request"]["prompt"]
