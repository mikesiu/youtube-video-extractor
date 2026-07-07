from fastapi import APIRouter

from ..config import get_settings
from ..db.schemas import LlmModelInfo, ModelListResponse
from ..services.llm.model_registry import ollama_model_info_list

router = APIRouter()

_OPENAI_DISPLAY_NAMES = {
    "openai/gpt-4o-mini": "GPT-4o Mini",
    "openai/gpt-4o": "GPT-4o",
    "openai/gpt-4.1-mini": "GPT-4.1 Mini",
}


@router.get("/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    s = get_settings()
    ollama_models = [
        LlmModelInfo(
            id=str(info["id"]),
            display_name=str(info["display_name"]),
            purpose=str(info["purpose"]),
            temperature=float(info["temperature"]),
            context=int(info["context"]),
        )
        for info in ollama_model_info_list(s)
    ]
    openai_models = [
        LlmModelInfo(
            id=model_id,
            display_name=_OPENAI_DISPLAY_NAMES.get(model_id, model_id),
            purpose="OpenAI BYOK",
            temperature=s.summarize_temperature,
            context=s.openai_max_context_tokens,
        )
        for model_id in s.openai_logical_models()
    ]
    llm_models = ollama_models + openai_models
    return ModelListResponse(
        asr=["whisperx", "sensevoice"],
        llm=s.all_llm_model_ids(),
        llm_models=llm_models,
    )
