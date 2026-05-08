import pytest

from app.services.youtube.url_parser import (
    InvalidYouTubeURLError,
    ParsedYouTubeURL,
    parse_youtube_url,
)

# ---------------------------------------------------------------------------
# Valid URL cases
# ---------------------------------------------------------------------------

VALID_CASES = [
    # (input_url, expected_video_id)
    (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://youtu.be/dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://youtu.be/dQw4w9WgXcQ?t=42",
        "dQw4w9WgXcQ",
    ),
    (
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    ),
    (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLtest&index=1",
        "dQw4w9WgXcQ",
    ),
    (
        "  https://www.youtube.com/watch?v=dQw4w9WgXcQ  ",  # leading/trailing whitespace
        "dQw4w9WgXcQ",
    ),
]


@pytest.mark.parametrize("url, expected_id", VALID_CASES)
def test_valid_urls(url: str, expected_id: str) -> None:
    result = parse_youtube_url(url)
    assert isinstance(result, ParsedYouTubeURL)
    assert result.video_id == expected_id
    assert result.normalized_url == f"https://www.youtube.com/watch?v={expected_id}"


# ---------------------------------------------------------------------------
# Invalid URL cases
# ---------------------------------------------------------------------------

INVALID_CASES = [
    "",                                           # empty
    "   ",                                        # whitespace only
    "not-a-url",                                  # bare string
    "dQw4w9WgXcQ",                               # bare video ID — not a URL
    "https://vimeo.com/123456789",               # wrong domain
    "https://www.youtube.com/channel/UCtest",    # channel URL, no video ID
    "https://www.youtube.com/watch",             # /watch with no v= param
    "https://www.youtube.com/watch?v=",          # v= param is empty
    "https://www.youtube.com/watch?v=tooshort",  # ID too short (8 chars)
    "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ", # wrong scheme
]


@pytest.mark.parametrize("url", INVALID_CASES)
def test_invalid_urls(url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        parse_youtube_url(url)


# ---------------------------------------------------------------------------
# Normalized URL is always the canonical watch URL
# ---------------------------------------------------------------------------

def test_normalized_url_is_canonical() -> None:
    result = parse_youtube_url("https://youtu.be/dQw4w9WgXcQ?t=99")
    assert result.normalized_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_result_is_frozen() -> None:
    result = parse_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    with pytest.raises((AttributeError, TypeError)):
        result.video_id = "something_else"  # type: ignore[misc]
