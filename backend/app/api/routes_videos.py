from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.post("/videos/extract")
def extract_video_disabled() -> dict[str, str]:
    raise HTTPException(
        status_code=410,
        detail="Legacy extraction endpoint retired. Use /api/transcripts endpoints (M1).",
    )
