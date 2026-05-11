import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, text
from sqlalchemy.orm import relationship

from .session import Base


def _new_id() -> str:
    return str(uuid.uuid4())


class Video(Base):
    __tablename__ = "videos"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, unique=True, nullable=False, index=True)
    source_kind = Column(
        String, nullable=False, default="youtube", server_default=text("'youtube'")
    )
    source_url = Column(String, nullable=False)
    title = Column(String, nullable=True)
    channel_name = Column(String, nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    thumbnail_url = Column(String, nullable=True)
    published_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    transcription_jobs = relationship(
        "TranscriptionJob", back_populates="video"
    )
    transcripts = relationship("Transcript", back_populates="video")


class TranscriptionJob(Base):
    __tablename__ = "transcription_jobs"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, ForeignKey("videos.id"), nullable=False)
    status = Column(String, nullable=False, default="queued")
    stage = Column(String, nullable=True)
    progress_pct = Column(Integer, nullable=True, default=0)
    source = Column(String, nullable=True)
    language = Column(String, nullable=True)
    transcript_id = Column(String, ForeignKey("transcripts.id"), nullable=True)
    asr_engine = Column(String, nullable=True, default="whisperx")
    error_message = Column(Text, nullable=True)
    warning_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    video = relationship("Video", back_populates="transcription_jobs")
    transcript = relationship("Transcript", foreign_keys=[transcript_id])


class Transcript(Base):
    __tablename__ = "transcripts"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, ForeignKey("videos.id"), nullable=False)
    source_type = Column(String, nullable=False)
    source_language = Column(String, nullable=True)
    raw_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    video = relationship("Video", back_populates="transcripts")
    segments = relationship("TranscriptSegment", back_populates="transcript")
    summaries = relationship("Summary", back_populates="transcript")


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id = Column(String, primary_key=True, default=_new_id)
    transcript_id = Column(String, ForeignKey("transcripts.id"), nullable=False)
    segment_id = Column(String, nullable=False)
    start_seconds = Column(Float, nullable=False)
    end_seconds = Column(Float, nullable=False)
    text = Column(Text, nullable=False)
    speaker = Column(String, nullable=True)
    source_label = Column(String, nullable=True)

    transcript = relationship("Transcript", back_populates="segments")


class Summary(Base):
    __tablename__ = "summaries"

    id = Column(String, primary_key=True, default=_new_id)
    transcript_id = Column(String, ForeignKey("transcripts.id"), nullable=False)
    model_id = Column(String, nullable=False)
    prompt_version = Column(String, nullable=False)
    is_truncated = Column(Boolean, nullable=False, default=False)
    content = Column(Text, nullable=False)
    token_usage_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    transcript = relationship("Transcript", back_populates="summaries")
