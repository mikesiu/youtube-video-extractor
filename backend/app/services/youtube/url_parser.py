import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

# YouTube video IDs are exactly 11 chars: alphanumeric, underscore, hyphen
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_VALID_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
    }
)

# Path prefixes that carry the video ID as the next segment
_PATH_PREFIXES = ("/shorts/", "/embed/", "/v/", "/e/")


class InvalidYouTubeURLError(ValueError):
    """Raised when a URL cannot be resolved to a valid YouTube video ID."""


@dataclass(frozen=True)
class ParsedYouTubeURL:
    video_id: str
    normalized_url: str  # always https://www.youtube.com/watch?v=<video_id>


def parse_youtube_url(url: str) -> ParsedYouTubeURL:
    """Parse and validate a YouTube URL, returning the normalized video ID.

    Supports:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/shorts/VIDEO_ID
    - https://www.youtube.com/embed/VIDEO_ID
    - https://m.youtube.com/watch?v=VIDEO_ID

    Raises InvalidYouTubeURLError for anything that does not resolve to a
    valid 11-character YouTube video ID.
    """
    url = url.strip()
    if not url:
        raise InvalidYouTubeURLError("URL must not be empty")

    try:
        parsed = urlparse(url)
    except Exception as exc:
        raise InvalidYouTubeURLError(f"Could not parse URL: {url!r}") from exc

    if parsed.scheme not in ("http", "https"):
        raise InvalidYouTubeURLError(
            f"URL must use http or https scheme, got {parsed.scheme!r}: {url!r}"
        )

    host = parsed.netloc.lower()
    if host not in _VALID_HOSTS:
        raise InvalidYouTubeURLError(
            f"Not a YouTube URL (unrecognized host {host!r}): {url!r}"
        )

    video_id: str | None = None

    if host == "youtu.be":
        # https://youtu.be/<video_id>[?t=...]
        video_id = parsed.path.lstrip("/").split("/")[0]
    else:
        # youtube.com / m.youtube.com / www.youtube.com
        path = parsed.path
        if path == "/watch":
            ids = parse_qs(parsed.query).get("v", [])
            video_id = ids[0] if ids else None
        else:
            for prefix in _PATH_PREFIXES:
                if path.startswith(prefix):
                    video_id = path[len(prefix) :].split("/")[0]
                    break

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise InvalidYouTubeURLError(
            f"Could not extract a valid video ID from URL: {url!r}"
        )

    return ParsedYouTubeURL(
        video_id=video_id,
        normalized_url=f"https://www.youtube.com/watch?v={video_id}",
    )
