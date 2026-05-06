from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.get("/jobs/{job_id}")
def get_job_status_disabled(job_id: str) -> dict[str, str]:
    raise HTTPException(
        status_code=410,
        detail=f"Legacy jobs endpoint retired for job {job_id}. Use /api/transcripts/{{id}}/status (M1).",
    )
