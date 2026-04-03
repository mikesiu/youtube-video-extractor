import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..db import crud_jobs, crud_results
from ..db.schemas import RequestMeta, ResultResponse, VideoMeta

router = APIRouter()


@router.get("/results/{job_id}", response_model=ResultResponse)
def get_result(job_id: str, db: Session = Depends(get_db)) -> ResultResponse:
    job = crud_jobs.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    result = crud_results.get_result_by_job_id(db, job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Result not yet available")

    video = job.video
    return ResultResponse(
        job_id=job_id,
        video=VideoMeta(
            video_id=video.video_id,
            title=video.title,
            channel=video.channel_name,
        )
        if video
        else None,
        request=RequestMeta(
            prompt=job.user_prompt,
            asr_engine=job.asr_engine or "",
            llm_model=job.llm_model or "",
            translation_target=job.translation_target,
        ),
        highlights=json.loads(result.highlights_json) if result.highlights_json else [],
        sections=json.loads(result.sections_json) if result.sections_json else [],
    )
