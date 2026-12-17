import pytest

from app.services.summarization.language import (
    build_knowledge_system_prompt,
    build_summarize_system_prompt,
    effective_prompt_version,
    knowledge_prompt_version,
    normalize_summary_language,
)


def test_normalize_defaults_to_english():
    assert normalize_summary_language(None) == "en"
    assert normalize_summary_language("") == "en"
    assert normalize_summary_language("  ") == "en"


def test_normalize_accepts_supported_languages():
    assert normalize_summary_language("en") == "en"
    assert normalize_summary_language("zh-Hant") == "zh-Hant"


def test_normalize_rejects_unsupported():
    with pytest.raises(ValueError, match="unsupported summary language"):
        normalize_summary_language("zh-Hans")


def test_effective_prompt_version_includes_language():
    assert effective_prompt_version("1", "en") == "1:en"
    assert effective_prompt_version("1", "zh-Hant") == "1:zh-Hant"


def test_build_system_prompt_english():
    out = build_summarize_system_prompt("Base prompt.", "en")
    assert out.startswith("Base prompt.")
    assert "Write the entire summary in English." in out


def test_build_system_prompt_traditional_chinese():
    out = build_summarize_system_prompt("Base prompt.", "zh-Hant")
    assert "Traditional Chinese" in out
    assert "繁體中文" in out
    assert "[hh:mm:ss]" in out


def test_knowledge_prompt_version_isolated():
    assert knowledge_prompt_version("1", "en") == "knowledge:1:en"
    assert knowledge_prompt_version("1", "zh-Hant") == "knowledge:1:zh-Hant"
    assert knowledge_prompt_version("1", "en") != effective_prompt_version("1", "en")


def test_build_knowledge_system_prompt_english():
    out = build_knowledge_system_prompt("Base knowledge.", "en")
    assert out.startswith("Base knowledge.")
    assert "Write the entire knowledge document in English." in out


def test_build_knowledge_system_prompt_traditional_chinese():
    out = build_knowledge_system_prompt("Base knowledge.", "zh-Hant")
    assert "Traditional Chinese" in out
    assert "knowledge document" in out
    assert "[hh:mm:ss]" in out
