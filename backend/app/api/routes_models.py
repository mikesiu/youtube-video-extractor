from fastapi import APIRouter

from ..db.schemas import ModelListResponse

router = APIRouter()


@router.get("/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    return ModelListResponse(
        asr=["faster_whisper", "dolphin"],
        llm=["qwen2.5-7b-instruct", "llama3.1-8b-instruct"],
    )
