import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import yt_dlp

from ...core.logging import get_logger

from .ytdlp_common import merge_ytdlp_opts

logger = get_logger(__name__)

# After the video's declared language (and its base tag), try these for caption tracks
# (Cantonese / Putonghua-heavy defaults per product needs, then English).
_CAPTION_LANG_FALLBACKS: tuple[str, ...] = (
    "zh",
    "yue",
    "zh-Hans",
    "zh-Hant",
    "zh-CN",
    "zh-TW",
    "en",
)


@dataclass
class CaptionSegment:
    segment_id: str
    start: float    # seconds
    end: float      # seconds
    text: str
    language: str


def caption_language_candidates(video_language: str | None) -> list[str]:
    """Ordered language tags to probe for YouTube subtitle tracks."""
    parts: list[str] = []
    if video_language and video_language.strip():
        vl = video_language.strip()
        parts.append(vl)
        if "-" in vl:
            parts.append(vl.split("-", 1)[0])
    for code in _CAPTION_LANG_FALLBACKS:
        if code not in parts:
            parts.append(code)
    return parts


def fetch_captions_from_info(
    info: dict,
    video_id: str,
    *,
    video_language: str | None = None,
) -> list[CaptionSegment]:
    """Download and parse native captions using pre-fetched yt-dlp ``info`` dict.

    Avoids a second ``extract_info`` call when the caller already has metadata.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    langs = caption_language_candidates(video_language)

    lang, source = _pick_caption_source_for_langs(info, langs)
    if lang is None:
        lang, source = _pick_any_caption_source(info)
    if lang is None:
        logger.info("No captions available for %s", video_id)
        return []

    logger.info(
        "Fetching %s captions for %s (language=%s)", source, video_id, lang
    )
    t0 = time.perf_counter()
    segments = _download_and_parse(url, lang, is_auto=(source == "auto"))
    elapsed = time.perf_counter() - t0
    logger.info(
        "caption_download_parse video_id=%s lang=%s source=%s segments=%d elapsed_s=%.2f",
        video_id,
        lang,
        source,
        len(segments),
        elapsed,
    )
    return segments


def fetch_captions(
    video_id: str,
    preferred_language: str = "en",
) -> list[CaptionSegment]:
    """Fetch captions for a YouTube video.

    Prefers human-authored subtitles over auto-generated captions.
    Returns an empty list (not an error) if no captions are available —
    the job system will fall back to ASR in that case.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"

    info = _extract_info(url)
    if info is None:
        logger.warning("No info returned by yt-dlp for %s — skipping captions", video_id)
        return []

    return fetch_captions_from_info(info, video_id, video_language=preferred_language)


def _pick_caption_source_for_langs(
    info: dict, langs: list[str]
) -> tuple[str | None, str | None]:
    """Match only the given language codes (manual tracks first, then auto)."""
    subtitles: dict = info.get("subtitles") or {}
    auto_captions: dict = info.get("automatic_captions") or {}
    for lang in langs:
        if lang in subtitles:
            return lang, "manual"
    for lang in langs:
        if lang in auto_captions:
            return lang, "auto"
    return None, None


def _pick_any_caption_source(info: dict) -> tuple[str | None, str | None]:
    """Prefer any human-authored track, then any auto track."""
    subtitles: dict = info.get("subtitles") or {}
    auto_captions: dict = info.get("automatic_captions") or {}
    if subtitles:
        return next(iter(subtitles)), "manual"
    if auto_captions:
        return next(iter(auto_captions)), "auto"
    return None, None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_info(url: str) -> dict | None:
    ydl_opts = merge_ytdlp_opts(
        {"quiet": True, "no_warnings": True, "skip_download": True}
    )
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=False)
    except Exception as exc:
        logger.warning("yt-dlp info extraction failed: %s", exc)
        return None


def _download_and_parse(url: str, lang: str, is_auto: bool) -> list[CaptionSegment]:
    """Download subtitle in json3 format to a temp dir and parse it."""
    with tempfile.TemporaryDirectory() as tmp:
        ydl_opts = merge_ytdlp_opts(
            {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "writesubtitles": not is_auto,
                "writeautomaticsub": is_auto,
                "subtitleslangs": [lang],
                "subtitlesformat": "json3",
                "outtmpl": str(Path(tmp) / "caption"),
            },
            throttle_requests=True,
        )
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            logger.warning("Caption download failed: %s", exc)
            return []

        json3_files = list(Path(tmp).glob("*.json3"))
        if not json3_files:
            logger.warning("No json3 subtitle file found for %s", url)
            return []

        return _parse_json3(json3_files[0], lang)


def _parse_json3(path: Path, language: str) -> list[CaptionSegment]:
    """Parse a yt-dlp json3 subtitle file into CaptionSegments."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse json3 subtitle file: %s", exc)
        return []

    segments: list[CaptionSegment] = []

    for i, event in enumerate(data.get("events", [])):
        start_ms: int = event.get("tStartMs", 0)
        duration_ms: int = event.get("dDurationMs", 0)
        segs = event.get("segs")
        if not segs:
            continue

        text = "".join(s.get("utf8", "") for s in segs).strip()
        if not text or text == "\n":
            continue

        segments.append(
            CaptionSegment(
                segment_id=f"seg_{i:05d}",
                start=start_ms / 1000.0,
                end=(start_ms + duration_ms) / 1000.0,
                text=text,
                language=language,
            )
        )

    return segments
