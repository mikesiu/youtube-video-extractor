"""Shared yt-dlp options for YouTube (EJS challenges, throttling)."""

from __future__ import annotations

from typing import Any

# Allow yt-dlp to fetch the external JS challenge solver when needed.
# See: https://github.com/yt-dlp/yt-dlp/wiki/EJS
_DEFAULT_REMOTE_COMPONENTS: frozenset[str] = frozenset({"ejs:github"})


def merge_ytdlp_opts(base: dict[str, Any] | None = None, *, throttle_requests: bool = False) -> dict[str, Any]:
    """Merge caller options with sane YouTube defaults.

    ``throttle_requests`` adds a short pause between HTTP requests during extraction;
    use for subtitle/audio downloads when rate-limit (429) is observed.
    """
    merged: dict[str, Any] = {"remote_components": set(_DEFAULT_REMOTE_COMPONENTS)}
    if throttle_requests:
        merged["sleep_interval_requests"] = 0.75
    if base:
        merged = {**merged, **base}
        if "remote_components" not in base:
            merged["remote_components"] = set(_DEFAULT_REMOTE_COMPONENTS)
    return merged
