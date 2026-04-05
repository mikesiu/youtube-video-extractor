from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..db import crud_jobs
from ..db.schemas import JobStatusResponse

router = APIRouter()


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str, db: Session = Depends(get_db)) -> JobStatusResponse:
    job = crud_jobs.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        stage=job.stage,
        progress_pct=job.progress_pct,
        video_id=job.video_id,
        error_message=job.error_message,
        warning_message=job.warning_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )
