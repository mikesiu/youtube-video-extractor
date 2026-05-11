import hashlib
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session, joinedload

from ..config import get_settings
from ..db import crud_jobs, schemas
from ..db.models import Transcript, TranscriptionJob
from ..dependencies import get_db
from ..services.jobs.task_dispatcher import dispatch_transcription_job
from ..services.transcription.media_probe import probe_media_duration_seconds
from ..services.transcription.timestamp_format import format_display_timestamp
from ..services.youtube.url_parser import InvalidYouTubeURLError, parse_youtube_url

router = APIRouter()


@router.post("/transcripts", response_model=schemas.TranscriptQueuedResponse)
def submit_transcription(
    body: schemas.TranscriptCreateRequest,
    db: Session = Depends(get_db),
) -> schemas.TranscriptQueuedResponse:
    try:
        parsed = parse_youtube_url(body.youtube_url)
    except InvalidYouTubeURLError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    video = crud_jobs.get_or_create_video_for_youtube(
        db,
        youtube_video_id=parsed.video_id,
        source_url=parsed.normalized_url,
    )
    job = crud_jobs.create_transcription_job(
        db, video.id, asr_engine=body.asr_engine
    )
    dispatch_transcription_job(job.id)
    return schemas.TranscriptQueuedResponse(transcript_job_id=job.id)


@router.post("/transcripts/upload", response_model=schemas.TranscriptQueuedResponse)
async def submit_transcription_upload(
    file: UploadFile = File(...),
    asr_engine: str = Form("whisperx"),
    db: Session = Depends(get_db),
) -> schemas.TranscriptQueuedResponse:
    settings = get_settings()
    engine = (asr_engine or "whisperx").strip().lower()
    if engine not in ("whisperx", "sensevoice"):
        raise HTTPException(status_code=422, detail="invalid asr_engine")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".mp4":
        raise HTTPException(
            status_code=422,
            detail="only_mp4_files_supported",
        )

    cache = Path(settings.audio_cache_dir)
    staging = cache / "uploads_staging"
    staging.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    part_path: Path | None = staging / f"{token}.part"

    h = hashlib.sha256()
    total = 0
    max_bytes = int(settings.max_upload_bytes)
    chunk_size = 1024 * 1024

    try:
        assert part_path is not None
        with part_path.open("wb") as out:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail="file_too_large")
                h.update(chunk)
                out.write(chunk)

        if total == 0:
            raise HTTPException(status_code=422, detail="empty_file")

        duration = probe_media_duration_seconds(part_path)
        if duration is None or duration <= 0:
            raise HTTPException(
                status_code=422,
                detail="file_not_readable_as_media",
            )

        digest = h.hexdigest()
        video = crud_jobs.get_or_create_video_for_upload(
            db,
            content_sha256_hex=digest,
            original_filename=file.filename or "upload.mp4",
        )
        dest_dir = cache / "uploads" / video.id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"source{suffix}"
        if dest.exists():
            dest.unlink()
        shutil.move(str(part_path), str(dest))
        part_path = None

        job = crud_jobs.create_transcription_job(db, video.id, asr_engine=engine)
        dispatch_transcription_job(job.id)
        return schemas.TranscriptQueuedResponse(transcript_job_id=job.id)
    finally:
        if part_path is not None and part_path.is_file():
            part_path.unlink(missing_ok=True)


@router.get(
    "/transcripts/{job_id}/status",
    response_model=schemas.TranscriptJobStatusResponse,
)
def transcription_status(
    job_id: str,
    db: Session = Depends(get_db),
) -> schemas.TranscriptJobStatusResponse:
    job = crud_jobs.get_transcription_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job_not_found")
    return schemas.TranscriptJobStatusResponse(
        status=job.status,
        stage=job.stage,
        progress_pct=job.progress_pct,
        error_message=job.error_message,
        warning=job.warning_message,
    )


@router.get("/transcripts/{job_id}", response_model=schemas.TranscriptDetailResponse)
def get_transcript_by_job(
    job_id: str,
    db: Session = Depends(get_db),
) -> schemas.TranscriptDetailResponse:
    job = (
        db.query(TranscriptionJob)
        .options(joinedload(TranscriptionJob.video))
        .filter(TranscriptionJob.id == job_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=404, detail="job_not_found")
    if job.status != "ready" or not job.transcript_id:
        raise HTTPException(status_code=409, detail="transcript_not_ready")

    transcript = (
        db.query(Transcript)
        .options(joinedload(Transcript.segments))
        .filter(Transcript.id == job.transcript_id)
        .first()
    )
    if transcript is None or job.video is None:
        raise HTTPException(status_code=404, detail="transcript_not_found")

    segs = sorted(transcript.segments, key=lambda s: s.start_seconds)
    segments_out = [
        schemas.TranscriptSegmentOut(
            timestamp=format_display_timestamp(s.start_seconds),
            text=s.text,
            start=s.start_seconds,
            end=s.end_seconds,
        )
        for s in segs
    ]
    v = job.video
    return schemas.TranscriptDetailResponse(
        transcript_id=transcript.id,
        video=schemas.VideoOut(
            video_id=v.video_id,
            title=v.title,
            channel=v.channel_name,
            duration_seconds=v.duration_seconds,
            thumbnail_url=v.thumbnail_url,
        ),
        source=job.source or transcript.source_type,
        language=job.language or transcript.source_language,
        segments=segments_out,
    )
