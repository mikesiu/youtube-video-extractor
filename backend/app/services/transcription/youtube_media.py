"""yt-dlp helpers: metadata, captions, and audio download."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import yt_dlp

from ..youtube.ytdlp_common import merge_ytdlp_opts

logger = logging.getLogger(__name__)


def fetch_video_info(url: str) -> dict[str, Any]:
    opts = merge_ytdlp_opts({"quiet": True, "skip_download": True})
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def download_audio_best(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    outtmpl = str(out_dir / f"{token}.%(ext)s")
    opts = merge_ytdlp_opts(
        {
            "quiet": True,
            "noprogress": True,
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
        },
        throttle_requests=True,
    )
    t0 = time.perf_counter()
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    elapsed = time.perf_counter() - t0
    # postprocessor writes .wav
    candidates = sorted(out_dir.glob(f"{token}.*"))
    for p in candidates:
        if p.suffix.lower() in (".wav", ".m4a", ".webm", ".opus"):
            logger.info(
                "yt_dlp_audio_download_ok elapsed_s=%.2f file=%s bytes=%s",
                elapsed,
                p.name,
                p.stat().st_size if p.is_file() else 0,
            )
            return p
    raise RuntimeError("yt-dlp did not produce an audio file we recognize")
