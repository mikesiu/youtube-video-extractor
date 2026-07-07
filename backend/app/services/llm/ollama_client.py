"""Ollama-backed LLM provider and registry.

OllamaClient calls Ollama's /api/chat REST endpoint using httpx (synchronous).
Model names are resolved from Settings so they are never hardcoded here.

Registry
--------
get_llm_provider(model_key) resolves a logical model key such as
"qwen3-14b" or "qwen2.5-7b-instruct" to the configured Ollama model name and returns a
ready-to-use OllamaClient.  Unknown keys raise LLMProviderError with a clear
message listing the available options.
"""

import json
import logging

import httpx

from ...config import get_settings
from .base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from .model_registry import get_ollama_definition, resolve_ollama_tag

logger = logging.getLogger(__name__)


class OllamaClient(LLMProvider):
    """LLMProvider that calls a local Ollama instance."""

    def __init__(
        self, model: str, base_url: str, timeout: int = 120, num_ctx: int = 32768
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._num_ctx = num_ctx

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> LLMResponse:
        opts: dict = {"num_ctx": self._num_ctx}
        if temperature is not None:
            opts["temperature"] = temperature
        payload: dict = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": opts,
        }
        if json_mode:
            payload["format"] = "json"

        try:
            response = httpx.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise LLMProviderError(
                f"Ollama request failed ({type(exc).__name__}): {exc}"
            ) from exc

        data = response.json()
        content: str = data.get("message", {}).get("content", "")

        parsed = None
        if json_mode:
            try:
                parsed = json.loads(content)
            except (json.JSONDecodeError, ValueError):
                logger.warning(
                    "OllamaClient: JSON parse failed for model %r — parsed will be None",
                    self._model,
                )

        return LLMResponse(content=content, parsed=parsed, model=self._model)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def get_llm_provider(model_key: str, *, timeout: int | None = None) -> LLMProvider:
    """Return a configured LLMProvider for the given logical model key.

    Args:
        model_key: A logical Ollama model id from the registry (e.g. "qwen3-14b").

    Returns:
        OllamaClient configured with the resolved Ollama model name.

    Raises:
        LLMProviderError: If model_key is not in the registry.
    """
    settings = get_settings()

    try:
        get_ollama_definition(model_key)
    except KeyError as exc:
        raise LLMProviderError(str(exc)) from exc

    return OllamaClient(
        model=resolve_ollama_tag(model_key, settings),
        base_url=settings.ollama_base_url,
        timeout=timeout if timeout is not None else settings.ollama_request_timeout,
        num_ctx=settings.ollama_num_ctx,
    )
