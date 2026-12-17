"""Output language helpers for prompt assembly and cache keys."""

from __future__ import annotations

from typing import Literal

SummaryLanguage = Literal["en", "zh-Hant"]

SUPPORTED_SUMMARY_LANGUAGES: tuple[SummaryLanguage, ...] = ("en", "zh-Hant")

_LANGUAGE_INSTRUCTIONS: dict[str, str] = {
    "en": "Write the entire summary in English.",
    "zh-Hant": (
        "Write the entire summary in Traditional Chinese (繁體中文 / zh-Hant). "
        "Keep all timestamps in `[hh:mm:ss]` form unchanged; do not translate "
        "timestamp markers."
    ),
}

_KNOWLEDGE_LANGUAGE_INSTRUCTIONS: dict[str, str] = {
    "en": "Write the entire knowledge document in English.",
    "zh-Hant": (
        "Write the entire knowledge document in Traditional Chinese "
        "(繁體中文 / zh-Hant). Keep all timestamps in `[hh:mm:ss]` form "
        "unchanged; do not translate timestamp markers. Keep Markdown "
        "heading markers (`#`, `##`, `###`) and list syntax unchanged."
    ),
}


def normalize_summary_language(language: str | None) -> SummaryLanguage:
    """Return a supported output language; default English when unset."""
    if language is None or not str(language).strip():
        return "en"
    key = str(language).strip()
    if key not in _LANGUAGE_INSTRUCTIONS:
        raise ValueError(f"unsupported summary language: {key}")
    return key  # type: ignore[return-value]


def effective_prompt_version(base_version: str, language: SummaryLanguage) -> str:
    """Fold language into the cache key so language switches miss the cache."""
    return f"{base_version}:{language}"


def knowledge_prompt_version(
    base_version: str, language: SummaryLanguage
) -> str:
    """Cache key for knowledge docs; isolated from summarize prompt versions."""
    return f"knowledge:{base_version}:{language}"


def build_summarize_system_prompt(
    base_prompt: str, language: SummaryLanguage
) -> str:
    instruction = _LANGUAGE_INSTRUCTIONS[language]
    base = base_prompt.rstrip()
    return f"{base}\n\n{instruction}"


def build_knowledge_system_prompt(
    base_prompt: str, language: SummaryLanguage
) -> str:
    instruction = _KNOWLEDGE_LANGUAGE_INSTRUCTIONS[language]
    base = base_prompt.rstrip()
    return f"{base}\n\n{instruction}"
