"""Post-processing corrections for known ASR mis-transcriptions of technical terms.

Each entry is a (pattern, replacement) pair where pattern is a compiled regex.
Patterns use word boundaries and case-insensitive matching where appropriate.
Replacements preserve the intended casing of the technical term.

Only applied to ASR output — YouTube captions are left untouched.
"""

import re

# Each tuple: (compiled pattern, replacement string)
# Order matters: more specific patterns should come first.
_CORRECTIONS: list[tuple[re.Pattern, str]] = [
    # "Queen 3" / "queen 3" → "Qwen 3"  (Qwen model family, e.g. Qwen 2.5, Qwen 3)
    # Anchored to a following version number so plain "Queen" is not changed.
    (re.compile(r"\bQueen\s*(\d)", re.IGNORECASE), r"Qwen \1"),

    # "chat GBT" / "chat gbt" / "ChatGBT" → "ChatGPT"
    (re.compile(r"\bchat[\s-]?gbt\b", re.IGNORECASE), "ChatGPT"),

    # "open ai" (two words) → "OpenAI"
    (re.compile(r"\bopen\s+ai\b", re.IGNORECASE), "OpenAI"),

    # "Meta lama" / "meta lama" → "Meta Llama"  (must come before standalone lama rule)
    (re.compile(r"\bMeta\s+[Ll]ama\b", re.IGNORECASE), "Meta Llama"),

    # "lama" / "Lama" as a standalone word → "Llama"
    # Excludes "llama" (already correct) and animal context is rare in tech videos.
    (re.compile(r"\bLama\b"), "Llama"),
    (re.compile(r"\blama\b"), "Llama"),

    # "mistral" casing variants → "Mistral"
    (re.compile(r"\bmistral\b", re.IGNORECASE), "Mistral"),

    # "anthropic" → "Anthropic"
    (re.compile(r"\banthropicai\b", re.IGNORECASE), "Anthropic"),
    (re.compile(r"\banthropc\b", re.IGNORECASE), "Anthropic"),
]


def apply_asr_corrections(text: str) -> str:
    """Apply all known ASR corrections to a single transcript segment's text.

    Args:
        text: Raw ASR text for one segment.

    Returns:
        Corrected text. Returns the original string unchanged if no corrections match.
    """
    for pattern, replacement in _CORRECTIONS:
        text = pattern.sub(replacement, text)
    return text
