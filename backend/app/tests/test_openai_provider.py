from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.services.llm_v2.exceptions import OpenAiUpstreamError
from app.services.llm_v2.openai_provider import (
    OpenAiSummarizeProvider,
    _openai_error_message,
)


def test_openai_error_message_from_json_envelope():
    r = httpx.Response(
        429,
        json={"error": {"message": "You exceeded your quota.", "type": "insufficient_quota"}},
    )
    assert "quota" in _openai_error_message(r)


def test_complete_raises_openai_upstream_on_429():
    err_resp = httpx.Response(
        429,
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        json={"error": {"message": "Rate limit"}},
    )

    with patch("httpx.Client") as mock_client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.__exit__.return_value = None
        inst.post = MagicMock(return_value=err_resp)
        mock_client_cls.return_value = inst
        with patch("app.services.llm_v2.openai_provider.get_settings") as gs:
            gs.return_value = MagicMock(
                openai_api_base="https://api.openai.com/v1",
                llm_completion_timeout=60,
            )
            p = OpenAiSummarizeProvider(
                api_model="gpt-4o-mini",
                api_key="sk-test",
            )
            with pytest.raises(OpenAiUpstreamError) as ei:
                p.complete(
                    system="s",
                    user="u",
                    temperature=0.1,
                    max_tokens=100,
                )
    assert ei.value.status_code == 429
