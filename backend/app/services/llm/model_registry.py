"""Central Ollama LLM model registry: internal keys, metadata, and tag resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...config import Settings


@dataclass(frozen=True)
class OllamaModelDefinition:
    internal_id: str
    settings_attr: str
    display_name: str
    purpose: str
    temperature: float
    context: int


OLLAMA_MODEL_DEFINITIONS: tuple[OllamaModelDefinition, ...] = (
    OllamaModelDefinition(
        internal_id="qwen3-14b",
        settings_attr="ollama_qwen3_model",
        display_name="Qwen3 14B",
        purpose="best general local extraction and summarization",
        temperature=0.2,
        context=32768,
    ),
    OllamaModelDefinition(
        internal_id="qwen2.5-7b-instruct",
        settings_attr="ollama_qwen25_7b_model",
        display_name="Qwen2.5 7B Instruct",
        purpose="fast fallback/general extraction",
        temperature=0.2,
        context=32768,
    ),
    OllamaModelDefinition(
        internal_id="gemma4-26b",
        settings_attr="ollama_gemma4_26b_model",
        display_name="Gemma 4 26B",
        purpose="higher-quality general summary/extraction, slower",
        temperature=0.2,
        context=32768,
    ),
    OllamaModelDefinition(
        internal_id="deepseek-r1-14b",
        settings_attr="ollama_deepseek_r1_14b_model",
        display_name="DeepSeek R1 14B",
        purpose="reasoning-focused extraction, may be verbose",
        temperature=0.2,
        context=32768,
    ),
)

_DEFINITION_BY_ID = {d.internal_id: d for d in OLLAMA_MODEL_DEFINITIONS}


def ollama_internal_ids() -> list[str]:
    return [d.internal_id for d in OLLAMA_MODEL_DEFINITIONS]


def get_ollama_definition(internal_id: str) -> OllamaModelDefinition:
    try:
        return _DEFINITION_BY_ID[internal_id]
    except KeyError as exc:
        available = ", ".join(f"'{k}'" for k in ollama_internal_ids())
        raise KeyError(
            f"Unknown LLM model key {internal_id!r}. Available: {available}"
        ) from exc


def resolve_ollama_tag(internal_id: str, settings: Settings) -> str:
    definition = get_ollama_definition(internal_id)
    return str(getattr(settings, definition.settings_attr))


def ollama_model_info_list(settings: Settings) -> list[dict[str, object]]:
    return [
        {
            "id": d.internal_id,
            "display_name": d.display_name,
            "purpose": d.purpose,
            "temperature": d.temperature,
            "context": d.context,
            "ollama_tag": resolve_ollama_tag(d.internal_id, settings),
        }
        for d in OLLAMA_MODEL_DEFINITIONS
    ]
