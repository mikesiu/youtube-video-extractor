from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, joinedload

from ..db import crud_jobs, schemas
from ..db.models import Transcript, TranscriptionJob
from ..dependencies import get_db
from ..services.jobs.task_dispatcher import dispatch_transcription_job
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
