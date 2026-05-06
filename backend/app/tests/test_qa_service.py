from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Transcript, TranscriptSegment, Video
from app.db.session import Base
from app.services.qa.constants import QA_REFUSAL_SENTINEL
from app.services.qa.errors import TranscriptTooLongError
from app.services.qa.qa_service import ask_transcript


def _mk_db():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)


def test_ask_in_scope_answer():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="vq1",
        video_id="vid1",
        source_url="https://www.youtube.com/watch?v=vid1",
    )
    tr = Transcript(
        id="tq1",
        video_id="vq1",
        source_type="youtube_captions",
    )
    db.add_all([v, tr])
    db.add(
        TranscriptSegment(
            id="sq1",
            transcript_id="tq1",
            segment_id="0",
            start_seconds=5.0,
            end_seconds=8.0,
            text="The capital of France is Paris.",
        )
    )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = "At [00:00:05] the transcript states the capital is Paris."
    completion.prompt_tokens = 100
    completion.completion_tokens = 20
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.qa.qa_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out = ask_transcript(
            db,
            transcript_id="tq1",
            question="What city is mentioned?",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        db.close()

    assert out.refused is False
    assert "Paris" in out.answer
    assert out.token_usage == {"input": 100, "output": 20}
    call_kw = mock_provider.complete.call_args.kwargs
    assert "Transcript:" in call_kw["user"]
    assert "Question: What city is mentioned?" in call_kw["user"]
    assert "[00:05]" in call_kw["user"]


def test_ask_refusal_exact_sentinel():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="vq2",
        video_id="vid2",
        source_url="https://www.youtube.com/watch?v=vid2",
    )
    tr = Transcript(
        id="tq2",
        video_id="vq2",
        source_type="youtube_captions",
    )
    db.add_all([v, tr])
    db.add(
        TranscriptSegment(
            id="sq2",
            transcript_id="tq2",
            segment_id="0",
            start_seconds=0,
            end_seconds=1,
            text="Hello world.",
        )
    )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = QA_REFUSAL_SENTINEL
    completion.prompt_tokens = 10
    completion.completion_tokens = 3
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.qa.qa_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out = ask_transcript(
            db,
            transcript_id="tq2",
            question="What is the stock price of Acme Corp?",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        db.close()

    assert out.refused is True
    assert out.answer == QA_REFUSAL_SENTINEL


def test_ask_transcript_too_long_before_provider():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="vq3",
        video_id="vid3",
        source_url="https://www.youtube.com/watch?v=vid3",
    )
    tr = Transcript(
        id="tq3",
        video_id="vq3",
        source_type="youtube_captions",
    )
    db.add_all([v, tr])
    db.add(
        TranscriptSegment(
            id="sq3",
            transcript_id="tq3",
            segment_id="0",
            start_seconds=0,
            end_seconds=1,
            text="Short.",
        )
    )
    db.commit()
    db.close()

    mock_provider = MagicMock()

    class _TinyQaSettings:
        qa_system_prompt = "You are a precise data extractor."
        qa_temperature = 0.1
        qa_max_output_tokens = 512
        qa_token_safety_margin = 50
        ollama_num_ctx = 80
        openai_max_context_tokens = 128000

        def all_llm_model_ids(self):
            return ["qwen2.5-7b-instruct"]

    def huge_count(text: str) -> int:
        return 5000 if "Transcript:" in text else max(1, len(text) // 4)

    with patch(
        "app.services.qa.qa_service.get_summarize_provider",
        return_value=mock_provider,
    ), patch(
        "app.services.qa.qa_service.get_settings",
        return_value=_TinyQaSettings(),
    ), patch(
        "app.services.qa.qa_service.count_tokens_ollama_heuristic",
        huge_count,
    ):
        db = Sess()
        try:
            ask_transcript(
                db,
                transcript_id="tq3",
                question="Anything?",
                model_id="qwen2.5-7b-instruct",
                openai_api_key=None,
            )
        except TranscriptTooLongError as exc:
            assert exc.estimated_prompt_tokens > 0
            assert exc.limit >= 0
        else:
            raise AssertionError("expected TranscriptTooLongError")
        db.close()

    mock_provider.complete.assert_not_called()
