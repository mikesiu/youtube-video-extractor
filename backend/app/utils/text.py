"""Text cleaning and measurement utilities."""

import re
import unicodedata

# Matches the position right after sentence-ending punctuation (. ! ?)
# that is followed by at least one whitespace character.  Used to split
# text into sentences without consuming the whitespace.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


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


def extract_opening_sentences(text: str, max_chars: int = 200) -> str:
    """Return the first one or two complete sentences from text, up to max_chars.

    Sentences are split on '. ', '! ', or '? '.  The result is built greedily:
    sentences are appended until the next would exceed max_chars.  If no
    sentence boundary is found within max_chars, the text is truncated at the
    last word boundary and '…' is appended.

    Args:
        text: Raw transcript text (will be cleaned before processing).
        max_chars: Soft upper bound on the returned string length.

    Returns:
        A readable excerpt of text that ends at a sentence boundary where
        possible, or at a word boundary with an ellipsis otherwise.
    """
    text = clean_text(text)
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    sentences = _SENTENCE_BOUNDARY.split(text)
    result = ""
    for sentence in sentences:
        candidate = (result + " " + sentence).strip() if result else sentence
        if len(candidate) <= max_chars:
            result = candidate
        else:
            break

    if result:
        return result

    # First sentence alone exceeds max_chars — truncate at a word boundary.
    first = sentences[0]
    if len(first) <= max_chars:
        return first
    truncated = first[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars // 3:
        truncated = truncated[:last_space]
    return truncated.rstrip() + "\u2026"


def derive_title_from_text(text: str, max_chars: int = 55) -> str:
    """Derive a short heuristic title from the beginning of text.

    Takes the first sentence and truncates to max_chars at a word boundary,
    appending '…' if truncated.  Trailing sentence-ending punctuation is
    stripped from the title so it reads cleanly as a label.

    Args:
        text: Raw transcript text (will be cleaned before processing).
        max_chars: Maximum character length of the returned title.

    Returns:
        A short title string, or an empty string if text is empty.
    """
    text = clean_text(text)
    if not text:
        return ""

    # Use the first sentence (or the full text if no sentence boundary exists)
    parts = _SENTENCE_BOUNDARY.split(text, maxsplit=1)
    first = parts[0].rstrip(".!?").strip()

    if not first:
        return ""
    if len(first) <= max_chars:
        return first

    truncated = first[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars // 3:
        truncated = truncated[:last_space]
    return truncated.rstrip() + "\u2026"
