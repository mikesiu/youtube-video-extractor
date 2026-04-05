from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class ExtractionRequest(BaseModel):
    youtube_url: str
    prompt: str
    transcript_source: str = "auto"          # auto | youtube_captions | stt
    asr_engine: str = "faster_whisper"       # faster_whisper | dolphin
    llm_model: str = "qwen2.5-7b-instruct"
    translation_target: Optional[str] = None
    output_mode: str = "highlights_first"    # highlights_first | full_detail
    noise_filter_level: str = "medium"       # low | medium | aggressive
    show_evidence: bool = True
    preserve_original_transcript: bool = True


# ---------------------------------------------------------------------------
# Job / extraction responses
# ---------------------------------------------------------------------------


class ExtractionResponse(BaseModel):
    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    stage: Optional[str] = None
    progress_pct: Optional[int] = None
    video_id: Optional[str] = None
    error_message: Optional[str] = None
    warning_message: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Model list
# ---------------------------------------------------------------------------


class ModelListResponse(BaseModel):
    asr: List[str]
    llm: List[str]


# ---------------------------------------------------------------------------
# Result response — mirrors the final result shape from the spec
# ---------------------------------------------------------------------------


class VideoMeta(BaseModel):
    video_id: str
    title: Optional[str] = None
    channel: Optional[str] = None


class RequestMeta(BaseModel):
    prompt: str
    asr_engine: str
    llm_model: str
    translation_target: Optional[str] = None


class HighlightItem(BaseModel):
    title: str
    timestamp: str
    summary: str
    chunk_ids: List[str]


class SectionPoint(BaseModel):
    timestamp: str
    detail: str


class SupportingSnippet(BaseModel):
    timestamp_start: str
    timestamp_end: str
    text: str


class SectionItem(BaseModel):
    title: str
    points: List[SectionPoint]
    supporting_script: List[SupportingSnippet]


class ResultResponse(BaseModel):
    job_id: str
    video: Optional[VideoMeta] = None
    request: Optional[RequestMeta] = None
    highlights: List[HighlightItem] = []
    sections: List[SectionItem] = []
