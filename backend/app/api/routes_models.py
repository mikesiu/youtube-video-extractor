from fastapi import APIRouter

from ..config import get_settings
from ..db.schemas import ModelListResponse

router = APIRouter()


@router.get("/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    s = get_settings()
    return ModelListResponse(
        asr=["whisperx", "sensevoice"],
        llm=s.all_llm_model_ids(),
    )
