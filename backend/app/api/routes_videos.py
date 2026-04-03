from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..db import crud_jobs, crud_videos
from ..db.schemas import ExtractionRequest, ExtractionResponse

router = APIRouter()


def _parse_video_id(url: str) -> str:
    """Minimal URL parsing — replaced in Phase 2 by the proper url_parser service."""
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]
    return url.rstrip("/").split("/")[-1]


@router.post("/videos/extract", response_model=ExtractionResponse)
def extract_video(
    request: ExtractionRequest, db: Session = Depends(get_db)
) -> ExtractionResponse:
    video_id = _parse_video_id(request.youtube_url)
    if not video_id:
        raise HTTPException(status_code=422, detail="Could not parse video ID from URL")

    video = crud_videos.get_video_by_video_id(db, video_id)
    if video is None:
        video = crud_videos.create_video(
            db, video_id=video_id, source_url=request.youtube_url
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

    # TODO Phase 7: dispatch background job

    return ExtractionResponse(job_id=job.id, status=job.status)
