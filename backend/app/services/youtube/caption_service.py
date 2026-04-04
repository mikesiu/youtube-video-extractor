import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yt_dlp

from ...core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CaptionSegment:
    segment_id: str
    start: float    # seconds
    end: float      # seconds
    text: str
    language: str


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

    lang, source = _pick_caption_source(info, preferred_language)
    if lang is None:
        logger.info("No captions available for %s", video_id)
        return []

    logger.info(
        "Fetching %s captions for %s (language=%s)", source, video_id, lang
    )
    return _download_and_parse(url, lang, is_auto=(source == "auto"))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_info(url: str) -> dict | None:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=False)
    except Exception as exc:
        logger.warning("yt-dlp info extraction failed: %s", exc)
        return None


def _pick_caption_source(
    info: dict, preferred_language: str
) -> tuple[str | None, str | None]:
    """Return (language_code, 'manual'|'auto') or (None, None) if unavailable."""
    subtitles: dict = info.get("subtitles") or {}
    auto_captions: dict = info.get("automatic_captions") or {}

    candidates = _language_candidates(preferred_language)

    # Prefer human-authored subtitles for an exact or base-language match
    for lang in candidates:
        if lang in subtitles:
            return lang, "manual"

    # Fall back to auto-generated captions
    for lang in candidates:
        if lang in auto_captions:
            return lang, "auto"

    # Last resort: any available language, human first
    if subtitles:
        return next(iter(subtitles)), "manual"
    if auto_captions:
        return next(iter(auto_captions)), "auto"

    return None, None


def _language_candidates(preferred: str) -> list[str]:
    """Return ordered list of language codes to try, including base language."""
    candidates = [preferred]
    if "-" in preferred:
        candidates.append(preferred.split("-")[0])
    return candidates


def _download_and_parse(url: str, lang: str, is_auto: bool) -> list[CaptionSegment]:
    """Download subtitle in json3 format to a temp dir and parse it."""
    with tempfile.TemporaryDirectory() as tmp:
        ydl_opts: dict = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": not is_auto,
            "writeautomaticsub": is_auto,
            "subtitleslangs": [lang],
            "subtitlesformat": "json3",
            "outtmpl": str(Path(tmp) / "caption"),
        }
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
