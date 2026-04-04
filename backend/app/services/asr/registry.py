"""ASR provider registry.

Kept in a separate module (not in base.py) to avoid circular imports:
  base.py ← faster_whisper_service.py ← transcript_normalizer.py ← caption_service.py
  registry.py imports all providers and base — it is always the leaf.
"""

from .base import ASRProvider
from .dolphin_service import DolphinService
from .faster_whisper_service import FasterWhisperService

ASR_REGISTRY: dict[str, type[ASRProvider]] = {
    "faster_whisper": FasterWhisperService,
    "dolphin": DolphinService,
}


def get_asr_provider(engine: str, **kwargs: object) -> ASRProvider:
    """Instantiate an ASR provider by its registry key.

    Args:
        engine: One of the keys in ASR_REGISTRY (e.g. "faster_whisper").
        **kwargs: Passed directly to the provider constructor.

    Returns:
        Configured ASRProvider instance (model not yet loaded).

    Raises:
        KeyError: with a helpful message listing available engines.
    """
    cls = ASR_REGISTRY.get(engine)
    if cls is None:
        available = ", ".join(f"'{k}'" for k in ASR_REGISTRY)
        raise KeyError(
            f"Unknown ASR engine {engine!r}. Available engines: {available}"
        )
    return cls(**kwargs)
