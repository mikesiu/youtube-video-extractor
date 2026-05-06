"""yt-dlp helpers: metadata, captions, and audio download."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import yt_dlp

logger = logging.getLogger(__name__)


def fetch_video_info(url: str) -> dict[str, Any]:
    opts: dict[str, Any] = {"quiet": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def download_audio_best(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    outtmpl = str(out_dir / f"{token}.%(ext)s")
    opts: dict[str, Any] = {
        "quiet": True,
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    # postprocessor writes .wav
    candidates = sorted(out_dir.glob(f"{token}.*"))
    for p in candidates:
        if p.suffix.lower() in (".wav", ".m4a", ".webm", ".opus"):
            return p
    raise RuntimeError("yt-dlp did not produce an audio file we recognize")


def try_download_english_vtt(url: str, workdir: Path) -> Path | None:
    """Return path to a .vtt file if English (or auto) captions exist."""
    workdir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(workdir / "subs")
    opts: dict[str, Any] = {
        "quiet": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en.*", "en"],
        "subtitlesformat": "vtt",
        "outtmpl": outtmpl,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        logger.info("caption download failed: %s", exc)
        return None

    vtts = list(workdir.glob("*.vtt"))
    if not vtts:
        vtts = list(workdir.rglob("*.vtt"))
    if not vtts:
        return None
    vtts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return vtts[0]
