"""Text cleaning and measurement utilities."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """Strip leading/trailing whitespace, collapse internal runs of whitespace,
    and apply NFC unicode normalisation."""
    text = unicodedata.normalize("NFC", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def char_count(text: str) -> int:
    """Return the character count of text after cleaning."""
    return len(clean_text(text))


def join_texts(parts: list[str], separator: str = " ") -> str:
    """Join non-empty, stripped parts with separator.

    Empty strings and whitespace-only strings are skipped so callers
    don't have to pre-filter their lists.
    """
    return separator.join(p.strip() for p in parts if p.strip())


def ends_with_sentence_boundary(text: str) -> bool:
    """Return True if text ends with a sentence-ending punctuation mark.

    Considers . ? and ! as boundaries. Ignores trailing whitespace.
    """
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in ".?!"
