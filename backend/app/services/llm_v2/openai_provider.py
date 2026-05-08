from __future__ import annotations

import httpx

from ...config import get_settings
from .base import LlmCompletion


class OpenAiSummarizeProvider:
    """BYOK OpenAI chat completions — API key only from the request."""

    def __init__(
        self,
        *,
        api_model: str,
        api_key: str,
    ) -> None:
        self._api_model = api_model
        self._api_key = api_key

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> LlmCompletion:
        settings = get_settings()
        url = settings.openai_api_base.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(
            connect=30.0,
            read=float(settings.llm_completion_timeout),
            write=30.0,
            pool=30.0,
        )
        with httpx.Client(timeout=timeout) as client:
            r = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._api_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            r.raise_for_status()
            data = r.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get(
            "content", ""
        )
        usage = data.get("usage") or {}
        return LlmCompletion(
            content=(content or "").strip(),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
