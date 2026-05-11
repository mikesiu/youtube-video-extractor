from __future__ import annotations

from ...config import get_settings
from .exceptions import MissingApiKeyError, UnknownModelError
from .ollama_provider import OllamaSummarizeProvider
from .openai_provider import OpenAiSummarizeProvider


def openai_api_model_for(logical_id: str) -> str:
    s = get_settings()
    mapping = {
        "openai/gpt-4o-mini": s.openai_gpt4o_mini_model,
        "openai/gpt-4o": s.openai_gpt4o_model,
        "openai/gpt-4.1-mini": s.openai_gpt41_mini_model,
    }
    if logical_id not in mapping:
        raise UnknownModelError(logical_id)
    return mapping[logical_id]


def get_summarize_provider(
    model_id: str,
    openai_api_key: str | None,
    openai_api_base: str | None = None,
):
    s = get_settings()
    if model_id in s.ollama_logical_models():
        return OllamaSummarizeProvider(model_id)
    if model_id in s.openai_logical_models():
        key = (openai_api_key or "").strip()
        if not key:
            raise MissingApiKeyError()
        api_model = openai_api_model_for(model_id)
        base = (openai_api_base or "").strip() or None
        return OpenAiSummarizeProvider(
            api_model=api_model,
            api_key=key,
            api_base=base,
        )
    raise UnknownModelError(model_id)
