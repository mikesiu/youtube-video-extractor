import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from .session import Base


def _new_id() -> str:
    return str(uuid.uuid4())


class Video(Base):
    __tablename__ = "videos"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, unique=True, nullable=False, index=True)
    source_url = Column(String, nullable=False)
    title = Column(String, nullable=True)
    channel_name = Column(String, nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    thumbnail_url = Column(String, nullable=True)
    published_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    jobs = relationship("Job", back_populates="video")
    transcripts = relationship("Transcript", back_populates="video")


class Job(Base):
    __tablename__ = "jobs"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, ForeignKey("videos.id"), nullable=False)
    status = Column(String, nullable=False, default="pending")
    stage = Column(String, nullable=True)            # current pipeline stage name
    progress_pct = Column(Integer, nullable=True, default=0)  # 0–100
    transcript_source_mode = Column(String, nullable=False, default="auto")
    asr_engine = Column(String, nullable=True)
    llm_model = Column(String, nullable=True)
    translation_target = Column(String, nullable=True)
    user_prompt = Column(Text, nullable=False)
    output_mode = Column(String, nullable=False, default="highlights_first")
    noise_filter_level = Column(String, nullable=False, default="medium")
    show_evidence = Column(Boolean, nullable=False, default=True)
    preserve_original_transcript = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    error_message = Column(Text, nullable=True)
    warning_message = Column(Text, nullable=True)   # non-fatal warnings (e.g. translation skipped)

    video = relationship("Video", back_populates="jobs")
    result = relationship("Result", back_populates="job", uselist=False)
    chunk_labels = relationship("ChunkLabel", back_populates="job")


class Transcript(Base):
    __tablename__ = "transcripts"

    id = Column(String, primary_key=True, default=_new_id)
    video_id = Column(String, ForeignKey("videos.id"), nullable=False)
    source_type = Column(String, nullable=False)  # youtube_captions | stt
    source_language = Column(String, nullable=True)
    target_language = Column(String, nullable=True)
    raw_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    video = relationship("Video", back_populates="transcripts")
    segments = relationship("TranscriptSegment", back_populates="transcript")
    chunks = relationship("TranscriptChunk", back_populates="transcript")


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id = Column(String, primary_key=True, default=_new_id)
    transcript_id = Column(String, ForeignKey("transcripts.id"), nullable=False)
    segment_id = Column(String, nullable=False)
    start_seconds = Column(Float, nullable=False)
    end_seconds = Column(Float, nullable=False)
    text = Column(Text, nullable=False)
    translated_text = Column(Text, nullable=True)
    speaker = Column(String, nullable=True)
    source_label = Column(String, nullable=True)

    transcript = relationship("Transcript", back_populates="segments")


class TranscriptChunk(Base):
    __tablename__ = "transcript_chunks"

    id = Column(String, primary_key=True, default=_new_id)
    transcript_id = Column(String, ForeignKey("transcripts.id"), nullable=False)
    chunk_id = Column(String, nullable=False)
    start_seconds = Column(Float, nullable=False)
    end_seconds = Column(Float, nullable=False)
    text = Column(Text, nullable=False)
    translated_text = Column(Text, nullable=True)
    embedding_vector = Column(Text, nullable=True)  # JSON-serialized list; SQLite has no vector type

    transcript = relationship("Transcript", back_populates="chunks")
    labels = relationship("ChunkLabel", back_populates="chunk")


class ChunkLabel(Base):
    __tablename__ = "chunk_labels"

    id = Column(String, primary_key=True, default=_new_id)
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False)
    chunk_id = Column(String, ForeignKey("transcript_chunks.id"), nullable=False)
    label = Column(String, nullable=False)
    confidence = Column(Float, nullable=True)
    matched_targets_json = Column(Text, nullable=True)  # JSON list
    reasons_json = Column(Text, nullable=True)           # JSON list

    job = relationship("Job", back_populates="chunk_labels")
    chunk = relationship("TranscriptChunk", back_populates="labels")


class Result(Base):
    __tablename__ = "results"

    id = Column(String, primary_key=True, default=_new_id)
    job_id = Column(String, ForeignKey("jobs.id"), nullable=False, unique=True)
    highlights_json = Column(Text, nullable=True)  # JSON list of HighlightItem
    sections_json = Column(Text, nullable=True)    # JSON list of SectionItem
    result_json = Column(Text, nullable=True)      # Full result envelope
    created_at = Column(DateTime, default=datetime.utcnow)

    job = relationship("Job", back_populates="result")
