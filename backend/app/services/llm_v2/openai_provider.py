from __future__ import annotations

import httpx

from ...config import get_settings
from .base import LlmCompletion
from .exceptions import OpenAiUpstreamError


class OpenAiSummarizeProvider:
    """BYOK OpenAI chat completions — API key only from the request."""

    def __init__(
        self,
        *,
        api_model: str,
        api_key: str,
        api_base: str | None = None,
    ) -> None:
        self._api_model = api_model
        self._api_key = api_key
        self._api_base = (api_base or "").strip().rstrip("/") or None

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> LlmCompletion:
        settings = get_settings()
        base = self._api_base or settings.openai_api_base.rstrip("/")
        url = base + "/chat/completions"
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
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError as exc:
                msg = _openai_error_message(exc.response)
                raise OpenAiUpstreamError(
                    status_code=exc.response.status_code,
                    message=msg,
                ) from exc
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


def _openai_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return (response.text or response.reason_phrase or "request_failed")[:800]
    if not isinstance(data, dict):
        return str(data)[:800]
    err = data.get("error")
    if isinstance(err, dict):
        m = err.get("message")
        if isinstance(m, str) and m.strip():
            return m.strip()[:800]
    if isinstance(err, str) and err.strip():
        return err.strip()[:800]
    return (response.reason_phrase or f"HTTP {response.status_code}")[:800]
