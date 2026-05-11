import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from .models import Transcript, TranscriptSegment, TranscriptionJob, Video


def get_or_create_video_for_youtube(
    db: Session,
    *,
    youtube_video_id: str,
    source_url: str,
) -> Video:
    row = db.query(Video).filter(Video.video_id == youtube_video_id).first()
    if row:
        return row
    video = Video(
        id=str(uuid.uuid4()),
        video_id=youtube_video_id,
        source_kind="youtube",
        source_url=source_url,
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    return video


def get_or_create_video_for_upload(
    db: Session,
    *,
    content_sha256_hex: str,
    original_filename: str,
) -> Video:
    logical_id = f"upload_{content_sha256_hex}"
    row = db.query(Video).filter(Video.video_id == logical_id).first()
    if row:
        row.title = original_filename or row.title
        db.commit()
        db.refresh(row)
        return row
    pk = str(uuid.uuid4())
    video = Video(
        id=pk,
        video_id=logical_id,
        source_kind="upload",
        source_url=f"upload://{pk}",
        title=original_filename or None,
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    return video


def update_video_metadata(
    db: Session,
    video_pk: str,
    *,
    title: str | None,
    channel_name: str | None,
    duration_seconds: int | None,
    thumbnail_url: str | None,
) -> None:
    video = db.query(Video).filter(Video.id == video_pk).first()
    if video is None:
        return
    video.title = title
    video.channel_name = channel_name
    video.duration_seconds = duration_seconds
    video.thumbnail_url = thumbnail_url
    db.commit()


def create_transcription_job(
    db: Session,
    video_pk: str,
    *,
    asr_engine: str | None = None,
) -> TranscriptionJob:
    engine = (asr_engine or "whisperx").strip().lower()
    if engine not in ("whisperx", "sensevoice"):
        engine = "whisperx"
    job = TranscriptionJob(
        id=str(uuid.uuid4()),
        video_id=video_pk,
        status="queued",
        progress_pct=0,
        asr_engine=engine,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_transcription_job(db: Session, job_id: str) -> TranscriptionJob | None:
    return (
        db.query(TranscriptionJob).filter(TranscriptionJob.id == job_id).first()
    )


def update_job_status(
    db: Session,
    job_id: str,
    status: str,
    error_message: str | None = None,
    stage: str | None = None,
    progress_pct: int | None = None,
) -> TranscriptionJob | None:
    job = get_transcription_job(db, job_id)
    if job is None:
        return None
    job.status = status
    job.updated_at = datetime.utcnow()
    if error_message is not None:
        job.error_message = error_message
    if stage is not None:
        job.stage = stage
    if progress_pct is not None:
        job.progress_pct = progress_pct
    db.commit()
    db.refresh(job)
    return job


def update_job_warning(db: Session, job_id: str, message: str) -> TranscriptionJob | None:
    job = get_transcription_job(db, job_id)
    if job is None:
        return None
    job.warning_message = message
    job.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(job)
    return job


def finalize_transcription_job(
    db: Session,
    job_id: str,
    *,
    transcript_id: str,
    source: str,
    language: str | None,
) -> TranscriptionJob | None:
    job = get_transcription_job(db, job_id)
    if job is None:
        return None
    job.transcript_id = transcript_id
    job.source = source
    job.language = language
    job.status = "ready"
    job.stage = "ready"
    job.progress_pct = 100
    job.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(job)
    return job


def create_transcript_with_segments(
    db: Session,
    *,
    video_pk: str,
    source_type: str,
    source_language: str | None,
    segments: list[tuple[str, float, float, str, str | None]],
) -> Transcript:
    """segments: (segment_id, start_s, end_s, text, source_label)"""
    transcript = Transcript(
        id=str(uuid.uuid4()),
        video_id=video_pk,
        source_type=source_type,
        source_language=source_language,
    )
    db.add(transcript)
    db.flush()
    for seg_id, start_s, end_s, text, label in segments:
        db.add(
            TranscriptSegment(
                id=str(uuid.uuid4()),
                transcript_id=transcript.id,
                segment_id=seg_id,
                start_seconds=start_s,
                end_seconds=end_s,
                text=text,
                source_label=label,
            )
        )
    db.commit()
    db.refresh(transcript)
    return transcript


def get_transcript_by_id(db: Session, transcript_id: str) -> Transcript | None:
    return db.query(Transcript).filter(Transcript.id == transcript_id).first()
