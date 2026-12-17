from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class LlmModelInfo(BaseModel):
    id: str
    display_name: str
    purpose: str
    temperature: float
    context: int


class ModelListResponse(BaseModel):
    asr: List[str]
    llm: List[str]
    llm_models: List[LlmModelInfo]


class TranscriptCreateRequest(BaseModel):
    youtube_url: str = Field(..., min_length=1)
    asr_engine: Literal["whisperx", "sensevoice"] = "whisperx"


class TranscriptQueuedResponse(BaseModel):
    transcript_job_id: str
    status: str = "queued"


class TranscriptJobStatusResponse(BaseModel):
    status: str
    stage: Optional[str] = None
    progress_pct: Optional[int] = None
    error_message: Optional[str] = None
    warning: Optional[str] = None


class TranscriptSegmentOut(BaseModel):
    timestamp: str
    text: str
    start: float
    end: float


class VideoOut(BaseModel):
    video_id: str
    title: Optional[str] = None
    channel: Optional[str] = None
    duration_seconds: Optional[int] = None
    thumbnail_url: Optional[str] = None


class TranscriptDetailResponse(BaseModel):
    transcript_id: str
    video: VideoOut
    source: str
    language: Optional[str] = None
    segments: List[TranscriptSegmentOut]


class SummarizeRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    # Output language for the summary prose (timestamps stay [hh:mm:ss]).
    language: Literal["en", "zh-Hant"] = "en"
    openai_api_key: Optional[str] = None
    openai_api_base: Optional[str] = None

    @field_validator("openai_api_base")
    @classmethod
    def normalize_openai_base(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().rstrip("/")
        if not s:
            return None
        if not (s.startswith("https://") or s.startswith("http://127.") or s.startswith("http://localhost")):
            raise ValueError(
                "openai_api_base must be https:// or http://127.* / http://localhost"
            )
        if len(s) > 2048:
            raise ValueError("openai_api_base too long")
        return s


class SummarizeResponse(BaseModel):
    summary_id: str
    content: str
    model_id: str
    cached: bool
    is_truncated: bool
    language: Literal["en", "zh-Hant"] = "en"


class SummaryDetailResponse(BaseModel):
    content: str
    model_id: str
    created_at: datetime
    is_truncated: bool

    model_config = {"from_attributes": True}


class KnowledgeRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    # Output language for the knowledge document (timestamps stay [hh:mm:ss]).
    language: Literal["en", "zh-Hant"] = "en"
    openai_api_key: Optional[str] = None
    openai_api_base: Optional[str] = None

    @field_validator("openai_api_base")
    @classmethod
    def normalize_openai_base(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().rstrip("/")
        if not s:
            return None
        if not (
            s.startswith("https://")
            or s.startswith("http://127.")
            or s.startswith("http://localhost")
        ):
            raise ValueError(
                "openai_api_base must be https:// or http://127.* / http://localhost"
            )
        if len(s) > 2048:
            raise ValueError("openai_api_base too long")
        return s


class KnowledgeResponse(BaseModel):
    knowledge_id: str
    content: str
    model_id: str
    cached: bool
    is_truncated: bool
    language: Literal["en", "zh-Hant"] = "en"



class QaRequest(BaseModel):
    question: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    openai_api_key: Optional[str] = None
    openai_api_base: Optional[str] = None

    @field_validator("openai_api_base")
    @classmethod
    def normalize_openai_base_qa(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip().rstrip("/")
        if not s:
            return None
        if not (s.startswith("https://") or s.startswith("http://127.") or s.startswith("http://localhost")):
            raise ValueError(
                "openai_api_base must be https:// or http://127.* / http://localhost"
            )
        if len(s) > 2048:
            raise ValueError("openai_api_base too long")
        return s


class QaTokenUsage(BaseModel):
    input: int
    output: int


class QaResponse(BaseModel):
    answer: str
    model_id: str
    token_usage: Optional[QaTokenUsage] = None
    refused: bool
    retrieval_used: bool
