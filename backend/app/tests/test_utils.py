"""Unit tests for utils/timecode.py and utils/text.py."""

import pytest

from app.utils.timecode import seconds_to_timecode, timecode_to_seconds
from app.utils.text import (
    char_count,
    clean_text,
    ends_with_sentence_boundary,
    join_texts,
)


# ---------------------------------------------------------------------------
# seconds_to_timecode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0.0, "00:00:00"),
        (1.0, "00:00:01"),
        (59.0, "00:00:59"),
        (60.0, "00:01:00"),
        (90.0, "00:01:30"),
        (151.0, "00:02:31"),
        (3599.0, "00:59:59"),
        (3600.0, "01:00:00"),
        (3661.0, "01:01:01"),
        (7322.0, "02:02:02"),
    ],
)
def test_seconds_to_timecode_basic(seconds: float, expected: str) -> None:
    assert seconds_to_timecode(seconds) == expected


def test_seconds_to_timecode_boundary_59_999() -> None:
    # 59.999 seconds → still in the 59-second mark, not rolled over to 00:01:00
    result = seconds_to_timecode(59.999)
    assert result == "00:00:59"


def test_seconds_to_timecode_boundary_3600() -> None:
    # Exactly one hour
    assert seconds_to_timecode(3600.0) == "01:00:00"


def test_seconds_to_timecode_boundary_just_under_hour() -> None:
    # 3599.999 → 00:59:59, not 01:00:00
    assert seconds_to_timecode(3599.999) == "00:59:59"


def test_seconds_to_timecode_with_ms_basic() -> None:
    assert seconds_to_timecode(1.75, include_ms=True) == "00:00:01.750"
    assert seconds_to_timecode(0.0, include_ms=True) == "00:00:00.000"
    assert seconds_to_timecode(3661.5, include_ms=True) == "01:01:01.500"


def test_seconds_to_timecode_with_ms_boundary_59_999() -> None:
    # 59.999 with milliseconds → "00:00:59.999"
    assert seconds_to_timecode(59.999, include_ms=True) == "00:00:59.999"


def test_seconds_to_timecode_negative_clamps_to_zero() -> None:
    assert seconds_to_timecode(-5.0) == "00:00:00"


# ---------------------------------------------------------------------------
# timecode_to_seconds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tc, expected",
    [
        ("00:00:00", 0.0),
        ("00:00:01", 1.0),
        ("00:01:00", 60.0),
        ("01:00:00", 3600.0),
        ("01:01:01", 3661.0),
        ("00:02:31", 151.0),
        ("00:00:01.500", 1.5),
        ("00:00:00.001", 0.001),
    ],
)
def test_timecode_to_seconds(tc: str, expected: float) -> None:
    assert timecode_to_seconds(tc) == pytest.approx(expected, abs=0.001)


def test_timecode_to_seconds_boundary_3600() -> None:
    assert timecode_to_seconds("01:00:00") == pytest.approx(3600.0)


def test_timecode_roundtrip() -> None:
    for original_seconds in [0.0, 1.0, 59.999, 3600.0, 3661.5, 7322.0]:
        tc = seconds_to_timecode(original_seconds, include_ms=True)
        parsed = timecode_to_seconds(tc)
        assert parsed == pytest.approx(original_seconds, abs=0.001), (
            f"Roundtrip failed for {original_seconds}: {tc!r} → {parsed}"
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "not-a-timecode",
        "1:2:3",            # too short (no zero-padding)
        "00:60:00",         # minutes out of range
        "00:00:60",         # seconds out of range
        "1234",
    ],
)
def test_timecode_to_seconds_invalid(invalid: str) -> None:
    with pytest.raises(ValueError):
        timecode_to_seconds(invalid)


# ---------------------------------------------------------------------------
# text utilities
# ---------------------------------------------------------------------------


def test_clean_text_strips_whitespace() -> None:
    assert clean_text("  hello  ") == "hello"


def test_clean_text_collapses_internal_whitespace() -> None:
    assert clean_text("hello   world") == "hello world"


def test_clean_text_normalises_newlines() -> None:
    assert clean_text("hello\nworld") == "hello world"
    assert clean_text("hello\t\tworld") == "hello world"


def test_clean_text_empty() -> None:
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_char_count_basic() -> None:
    assert char_count("hello") == 5
    assert char_count("  hello  ") == 5


def test_char_count_empty() -> None:
    assert char_count("") == 0


@pytest.mark.parametrize(
    "text, expected",
    [
        ("This is a sentence.", True),
        ("Is this a question?", True),
        ("What an exclamation!", True),
        ("No boundary here", False),
        ("Trailing comma,", False),
        ("  ends with dot.  ", True),   # trailing whitespace ignored
        ("", False),
    ],
)
def test_ends_with_sentence_boundary(text: str, expected: bool) -> None:
    assert ends_with_sentence_boundary(text) == expected


def test_join_texts_basic() -> None:
    assert join_texts(["hello", "world"]) == "hello world"


def test_join_texts_skips_blank() -> None:
    assert join_texts(["hello", "", "  ", "world"]) == "hello world"


def test_join_texts_custom_separator() -> None:
    assert join_texts(["a", "b", "c"], separator=", ") == "a, b, c"


def test_join_texts_empty_list() -> None:
    assert join_texts([]) == ""
