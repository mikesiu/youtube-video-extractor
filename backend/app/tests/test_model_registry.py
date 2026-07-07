import pytest

from app.config import get_settings
from app.services.llm.model_registry import (
    OLLAMA_MODEL_DEFINITIONS,
    get_ollama_definition,
    ollama_internal_ids,
    ollama_model_info_list,
    resolve_ollama_tag,
)
from app.services.llm.ollama_client import get_llm_provider
from app.services.llm.base import LLMProviderError


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("internal_id", "settings_attr", "default_tag"),
    [
        ("qwen3-14b", "ollama_qwen3_model", "qwen3:14b"),
        ("qwen2.5-7b-instruct", "ollama_qwen25_7b_model", "qwen2.5:7b-instruct"),
        ("gemma4-26b", "ollama_gemma4_26b_model", "gemma4:26b"),
        ("deepseek-r1-14b", "ollama_deepseek_r1_14b_model", "deepseek-r1:14b"),
    ],
)
def test_resolve_ollama_tag(internal_id, settings_attr, default_tag):
    settings = get_settings()
    assert resolve_ollama_tag(internal_id, settings) == default_tag
    assert getattr(settings, settings_attr) == default_tag


def test_ollama_internal_ids_match_registry():
    assert ollama_internal_ids() == [d.internal_id for d in OLLAMA_MODEL_DEFINITIONS]


def test_model_metadata_fields():
    settings = get_settings()
    info = ollama_model_info_list(settings)
    assert len(info) == 4
    qwen3 = next(item for item in info if item["id"] == "qwen3-14b")
    assert qwen3["display_name"] == "Qwen3 14B"
    assert qwen3["purpose"] == "best general local extraction and summarization"
    assert qwen3["temperature"] == 0.2
    assert qwen3["context"] == 32768
    assert qwen3["ollama_tag"] == "qwen3:14b"


@pytest.mark.parametrize(
    "internal_id",
    ["qwen3-14b", "qwen2.5-7b-instruct", "gemma4-26b", "deepseek-r1-14b"],
)
def test_get_llm_provider_resolves_internal_key(internal_id):
    settings = get_settings()
    provider = get_llm_provider(internal_id)
    assert provider._model == resolve_ollama_tag(internal_id, settings)


def test_get_llm_provider_unknown_key_raises():
    with pytest.raises(LLMProviderError, match="Unknown LLM model key"):
        get_llm_provider("unknown-model")


def test_get_ollama_definition_unknown_raises():
    with pytest.raises(KeyError, match="Unknown LLM model key"):
        get_ollama_definition("not-a-model")
