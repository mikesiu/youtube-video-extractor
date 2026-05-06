from fastapi import APIRouter

from ..db.schemas import ModelListResponse

router = APIRouter()


@router.get("/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    return ModelListResponse(
        asr=["whisperx"],
        llm=[],
    )
