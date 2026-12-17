from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Transcript, TranscriptSegment, Video
from app.db.session import Base
from app.services.knowledge.knowledge_service import generate_knowledge_document


def _mk_db():
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(eng)
    return sessionmaker(autocommit=False, autoflush=False, bind=eng)


def _seed_transcript(db):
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
            text="Hello knowledge",
        )
    )
    db.commit()


def test_knowledge_uses_cache_second_call():
    Sess = _mk_db()
    db = Sess()
    _seed_transcript(db)
    db.close()

    completion = MagicMock()
    completion.content = "# Doc\n\n## Overview\nNotes."
    completion.prompt_tokens = 10
    completion.completion_tokens = 5

    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.knowledge.knowledge_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out1 = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out1.cached is False
        assert "Overview" in out1.content
        db.close()

        db = Sess()
        out2 = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out2.cached is True
        assert out2.knowledge_id == out1.knowledge_id
        db.close()

    assert mock_provider.complete.call_count == 1


def test_knowledge_cache_isolated_from_summary_and_language():
    Sess = _mk_db()
    db = Sess()
    _seed_transcript(db)
    db.close()

    completion = MagicMock()
    completion.content = "knowledge-en"
    completion.prompt_tokens = 10
    completion.completion_tokens = 5
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.knowledge.knowledge_service.get_summarize_provider",
        return_value=mock_provider,
    ), patch(
        "app.services.summarization.summarize_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        from app.services.summarization.summarize_service import summarize_transcript

        db = Sess()
        k_en = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="en",
        )
        db.close()

        completion.content = "knowledge-zh"
        db = Sess()
        k_zh = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="zh-Hant",
        )
        assert k_zh.cached is False
        assert k_zh.knowledge_id != k_en.knowledge_id
        db.close()

        completion.content = "summary-en"
        db = Sess()
        s_en = summarize_transcript(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="en",
        )
        assert s_en.cached is False
        assert s_en.summary_id != k_en.knowledge_id
        db.close()

        db = Sess()
        k_en2 = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
            language="en",
        )
        assert k_en2.cached is True
        assert k_en2.knowledge_id == k_en.knowledge_id
        db.close()


@dataclass
class _TinyCtxSettings:
    knowledge_system_prompt: str = "You write knowledge docs."
    knowledge_prompt_version: str = "1"
    knowledge_temperature: float = 0.3
    knowledge_max_output_tokens: int = 100
    knowledge_token_safety_margin: int = 50
    summarize_system_prompt: str = "You summarize."
    summarize_prompt_version: str = "1"
    summarize_temperature: float = 0.3
    summarize_max_output_tokens: int = 100
    summarize_token_safety_margin: int = 50
    llm_completion_timeout: int = 60
    ollama_num_ctx: int = 200
    openai_max_context_tokens: int = 128000
    openai_api_base: str = "https://api.openai.com/v1"

    def all_llm_model_ids(self):
        return [
            "qwen2.5-7b-instruct",
            "llama3.1-8b-instruct",
            "openai/gpt-4o-mini",
        ]


def test_knowledge_marks_truncated_when_context_tiny():
    Sess = _mk_db()
    db = Sess()
    v = Video(
        id="v1",
        video_id="dQw4w9WgXcQ",
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    tr = Transcript(id="t1", video_id="v1", source_type="youtube_captions")
    db.add_all([v, tr])
    for i in range(40):
        db.add(
            TranscriptSegment(
                id=f"s{i}",
                transcript_id="t1",
                segment_id=str(i),
                start_seconds=float(i),
                end_seconds=float(i + 1),
                text=("word " * 20).strip(),
            )
        )
    db.commit()
    db.close()

    completion = MagicMock()
    completion.content = "truncated-doc"
    completion.prompt_tokens = 1
    completion.completion_tokens = 1
    mock_provider = MagicMock()
    mock_provider.complete.return_value = completion

    with patch(
        "app.services.knowledge.knowledge_service.get_settings",
        return_value=_TinyCtxSettings(),
    ), patch(
        "app.services.knowledge.knowledge_service.get_summarize_provider",
        return_value=mock_provider,
    ):
        db = Sess()
        out = generate_knowledge_document(
            db,
            transcript_id="t1",
            model_id="qwen2.5-7b-instruct",
            openai_api_key=None,
        )
        assert out.is_truncated is True
        db.close()
