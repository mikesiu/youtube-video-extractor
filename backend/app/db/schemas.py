from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class ExtractionRequest(BaseModel):
    youtube_url: str
    transcript_source: str = "auto"
    asr_engine: Optional[str] = None
    llm_model: Optional[str] = None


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


class ModelListResponse(BaseModel):
    asr: List[str]
    llm: List[str]
