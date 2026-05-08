from dataclasses import dataclass
from datetime import datetime, timezone

import yt_dlp

from ...core.logging import get_logger

from .ytdlp_common import merge_ytdlp_opts

logger = get_logger(__name__)


class MetadataFetchError(RuntimeError):
    """Raised when metadata cannot be retrieved for a video."""


@dataclass
class VideoMetadata:
    video_id: str
    title: str
    channel_name: str
    duration_seconds: int
    thumbnail_url: str | None
    published_at: datetime | None


def fetch_metadata(video_id: str) -> VideoMetadata:
    """Fetch video metadata from YouTube using yt-dlp.

    Raises MetadataFetchError on failure.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = merge_ytdlp_opts(
        {"quiet": True, "no_warnings": True, "skip_download": True}
    )

    logger.info("Fetching metadata for video_id=%s", video_id)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise MetadataFetchError(
            f"Failed to fetch metadata for {video_id!r}: {exc}"
        ) from exc

    if info is None:
        raise MetadataFetchError(f"yt-dlp returned no info for {video_id!r}")

    return VideoMetadata(
        video_id=video_id,
        title=info.get("title") or "",
        channel_name=info.get("uploader") or info.get("channel") or "",
        duration_seconds=int(info.get("duration") or 0),
        thumbnail_url=info.get("thumbnail"),
        published_at=_parse_upload_date(info.get("upload_date")),
    )


def _parse_upload_date(upload_date: str | None) -> datetime | None:
    """Convert yt-dlp's YYYYMMDD string to a timezone-aware datetime."""
    if not upload_date or len(upload_date) != 8:
        return None
    try:
        return datetime(
            int(upload_date[:4]),
            int(upload_date[4:6]),
            int(upload_date[6:8]),
            tzinfo=timezone.utc,
        )
    except ValueError:
        return None
