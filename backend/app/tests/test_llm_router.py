import pytest

from app.services.llm_v2.exceptions import MissingApiKeyError, UnknownModelError
from app.services.llm_v2.ollama_provider import OllamaSummarizeProvider
from app.services.llm_v2.openai_provider import OpenAiSummarizeProvider
from app.services.llm_v2.router import get_summarize_provider


def test_ollama_model_returns_ollama_provider():
    p = get_summarize_provider("qwen2.5-7b-instruct", None)
    assert isinstance(p, OllamaSummarizeProvider)


def test_ollama_light_model_returns_ollama_provider():
    p = get_summarize_provider("qwen2.5:1.5b", None)
    assert isinstance(p, OllamaSummarizeProvider)


def test_openai_model_without_key_raises():
    with pytest.raises(MissingApiKeyError):
        get_summarize_provider("openai/gpt-4o-mini", None)
    with pytest.raises(MissingApiKeyError):
        get_summarize_provider("openai/gpt-4o-mini", "   ")


def test_openai_model_with_key_returns_openai_provider():
    p = get_summarize_provider("openai/gpt-4o-mini", "sk-test-key-for-unit-test")
    assert isinstance(p, OpenAiSummarizeProvider)


def test_openai_model_with_custom_base():
    p = get_summarize_provider(
        "openai/gpt-4o-mini",
        "sk-test-key-for-unit-test",
        openai_api_base="https://example.invalid/v1",
    )
    assert isinstance(p, OpenAiSummarizeProvider)
    assert p._api_base == "https://example.invalid/v1"


def test_unknown_model_raises():
    with pytest.raises(UnknownModelError):
        get_summarize_provider("unknown/model", None)
