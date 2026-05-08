from __future__ import annotations

from ...config import get_settings
from ..llm.base import LLMMessage
from ..llm.ollama_client import OllamaClient, get_llm_provider as get_ollama_client
from .base import LlmCompletion


class OllamaSummarizeProvider:
    """M3 adapter: logical model_id → OllamaClient.chat."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id
        settings = get_settings()
        self._client: OllamaClient = get_ollama_client(
            model_id,
            timeout=max(
                settings.ollama_request_timeout,
                settings.llm_completion_timeout,
            ),
        )

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> LlmCompletion:
        settings = get_settings()
        messages = [
            LLMMessage("system", system),
            LLMMessage("user", user),
        ]
        _ = max_tokens  # Ollama uses num_predict via options if needed later
        resp = self._client.chat(messages, temperature=temperature)
        return LlmCompletion(
            content=resp.content.strip(),
            prompt_tokens=None,
            completion_tokens=None,
        )
