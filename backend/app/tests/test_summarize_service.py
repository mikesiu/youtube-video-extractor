from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Transcript, TranscriptSegment, Video
from app.db.session import Base
from app.services.summarization.summarize_service import summarize_transcript


def _mk_db():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)


def test_summarize_uses_cache_second_call():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="v1",
        video_id="dQw4w9WgXcQ",
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    tr = Transcript(
        id="t1",
        video_id="v1",
        source_type="youtube_captions",
    )
    db.add_all([v, tr])
    db.add(
        TranscriptSegment(
            id="s1",
            transcript_id="t1",
            segment_id="0",
            start_seconds=0,
            end_seconds=2,
            text="Hello",
        )
    )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = "Summary text."
    completion.prompt_tokens = 10
    completion.completion_tokens = 5

    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.summarization.summarize_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out1 = summarize_transcript(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out1.cached is False
        assert out1.content == "Summary text."
        db.close()

        db = Sess()
        out2 = summarize_transcript(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out2.cached is True
        assert out2.summary_id == out1.summary_id
        db.close()

    assert mock_provider.complete.call_count == 1


@dataclass
class _TinyCtxSettings:
    summarize_system_prompt: str = "You summarize."
    summarize_prompt_version: str = "1"
    summarize_temperature: float = 0.3
    summarize_max_output_tokens: int = 100
    summarize_token_safety_margin: int = 50
    llm_completion_timeout: int = 60
    ollama_num_ctx: int = 200
    openai_max_context_tokens: int = 128000

    def all_llm_model_ids(self):
        return [
            "qwen2.5-7b-instruct",
            "llama3.1-8b-instruct",
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "openai/gpt-4.1-mini",
        ]


def test_summarize_truncation_flag_on_tiny_budget():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="v2",
        video_id="jNQXAC9IVRw",
        source_url="https://www.youtube.com/watch?v=jNQXAC9IVRw",
    )
    tr = Transcript(
        id="t2",
        video_id="v2",
        source_type="whisperx",
    )
    db.add_all([v, tr])
    for i in range(20):
        db.add(
            TranscriptSegment(
                id=f"seg{i}",
                transcript_id="t2",
                segment_id=str(i),
                start_seconds=float(i * 2),
                end_seconds=float(i * 2 + 1),
                text=f"Line {i} with some words.",
            )
        )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = "Short."
    completion.prompt_tokens = 1
    completion.completion_tokens = 1
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    def fake_count(text: str) -> int:
        return max(1, len(text) // 2)

    with patch(
        "app.services.summarization.summarize_service.get_summarize_provider",
        return_value=mock_provider,
    ), patch(
        "app.services.summarization.summarize_service.get_settings",
        return_value=_TinyCtxSettings(),
    ), patch(
        "app.services.summarization.summarize_service.count_tokens_ollama_heuristic",
        fake_count,
    ):
        db = Sess()
        out = summarize_transcript(
            db,
            transcript_id="t2",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out.is_truncated is True
        call_kw = mock_provider.complete.call_args.kwargs
        assert "Middle of transcript omitted" in call_kw["user"]
        db.close()


def test_summarize_zh_hant_prompt_and_cache_isolation():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="v3",
        video_id="aaaaaaaaaaa",
        source_url="https://www.youtube.com/watch?v=aaaaaaaaaaa",
    )
    tr = Transcript(
        id="t3",
        video_id="v3",
        source_type="youtube_captions",
    )
    db.add_all([v, tr])
    db.add(
        TranscriptSegment(
            id="s3",
            transcript_id="t3",
            segment_id="0",
            start_seconds=0,
            end_seconds=2,
            text="Hello",
        )
    )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = "摘要內容。"
    completion.prompt_tokens = 10
    completion.completion_tokens = 5
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.summarization.summarize_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out_zh = summarize_transcript(
            db,
            transcript_id="t3",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="zh-Hant",
        )
        assert out_zh.cached is False
        assert out_zh.language == "zh-Hant"
        zh_system = mock_provider.complete.call_args.kwargs["system"]
        assert "Traditional Chinese" in zh_system
        assert "繁體中文" in zh_system
        db.close()

        completion_en = MagicMock()
        completion_en.content = "English summary."
        completion_en.prompt_tokens = 10
        completion_en.completion_tokens = 5
        mock_provider.complete.return_value = completion_en

        db = Sess()
        out_en = summarize_transcript(
            db,
            transcript_id="t3",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="en",
        )
        assert out_en.cached is False
        assert out_en.language == "en"
        assert out_en.summary_id != out_zh.summary_id
        en_system = mock_provider.complete.call_args.kwargs["system"]
        assert "Write the entire summary in English." in en_system
        db.close()

        db = Sess()
        out_zh_cached = summarize_transcript(
            db,
            transcript_id="t3",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="zh-Hant",
        )
        assert out_zh_cached.cached is True
        assert out_zh_cached.summary_id == out_zh.summary_id
        db.close()

    # One zh call + one en call; second zh hits cache.
    assert mock_provider.complete.call_count == 2
