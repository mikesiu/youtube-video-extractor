from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..db import crud_jobs, crud_videos
from ..db.schemas import ExtractionRequest, ExtractionResponse
from ..services.jobs.task_dispatcher import dispatch_extraction_job
from ..services.youtube.url_parser import InvalidYouTubeURLError, parse_youtube_url

router = APIRouter()


@router.post("/videos/extract", response_model=ExtractionResponse)
def extract_video(
    request: ExtractionRequest, db: Session = Depends(get_db)
) -> ExtractionResponse:
    try:
        parsed = parse_youtube_url(request.youtube_url)
    except InvalidYouTubeURLError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    video = crud_videos.get_video_by_video_id(db, parsed.video_id)
    if video is None:
        video = crud_videos.create_video(
            db, video_id=parsed.video_id, source_url=parsed.normalized_url
        )

    job = crud_jobs.create_job(
        db,
        video_pk=video.id,
        user_prompt=request.prompt,
        transcript_source_mode=request.transcript_source,
        asr_engine=request.asr_engine,
        llm_model=request.llm_model,
        translation_target=request.translation_target,
        output_mode=request.output_mode,
        noise_filter_level=request.noise_filter_level,
        show_evidence=request.show_evidence,
        preserve_original_transcript=request.preserve_original_transcript,
    )

    dispatch_extraction_job(job.id)

    return ExtractionResponse(job_id=job.id, status=job.status)
