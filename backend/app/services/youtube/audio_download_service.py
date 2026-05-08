import shutil
import subprocess
from pathlib import Path

import yt_dlp

from ...core.logging import get_logger

from .ytdlp_common import merge_ytdlp_opts

logger = get_logger(__name__)

_WAV_SUFFIX = ".wav"
_FFMPEG_SAMPLE_RATE = "16000"
_FFMPEG_CHANNELS = "1"


class AudioDownloadError(RuntimeError):
    """Raised when audio download or conversion fails."""


def download_audio(video_id: str, output_dir: Path) -> Path:
    """Download audio from YouTube and convert to 16kHz mono WAV.

    Returns the path to the cached WAV file. If the file already exists
    the download is skipped entirely.

    Raises:
        FileNotFoundError: if ffmpeg is not on PATH.
        AudioDownloadError: if yt-dlp download or ffmpeg conversion fails.
    """
    _require_ffmpeg()

    output_dir.mkdir(parents=True, exist_ok=True)
    wav_path = output_dir / f"{video_id}{_WAV_SUFFIX}"

    if wav_path.exists():
        logger.info("Audio cache hit for %s — skipping download", video_id)
        return wav_path

    raw_path = _download_raw(video_id, output_dir)
    try:
        _convert_to_wav(raw_path, wav_path)
    finally:
        if raw_path.exists() and raw_path != wav_path:
            raw_path.unlink(missing_ok=True)

    logger.info("Audio ready at %s", wav_path)
    return wav_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg is not installed or not on PATH. "
            "Install with: sudo apt install ffmpeg  "
            "(or: brew install ffmpeg on macOS)"
        )


def _download_raw(video_id: str, output_dir: Path) -> Path:
    """Download best available audio stream. Returns path to the downloaded file."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    outtmpl = str(output_dir / f"{video_id}.%(ext)s")

    ydl_opts = merge_ytdlp_opts(
        {
            "quiet": True,
            "noprogress": True,
            "no_warnings": True,
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            # No post-processing — conversion is handled by _convert_to_wav
            "postprocessors": [],
        },
        throttle_requests=True,
    )

    logger.info("Downloading audio for video_id=%s", video_id)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        raise AudioDownloadError(
            f"Failed to download audio for {video_id!r}: {exc}"
        ) from exc

    if info is None:
        raise AudioDownloadError(f"yt-dlp returned no info for {video_id!r}")

    # Resolve the actual file that was written
    ext = info.get("ext") or "webm"
    raw_path = output_dir / f"{video_id}.{ext}"

    if not raw_path.exists():
        # yt-dlp may have chosen a different container — find what was written
        candidates = [
            p for p in output_dir.glob(f"{video_id}.*") if p.suffix != _WAV_SUFFIX
        ]
        if not candidates:
            raise AudioDownloadError(
                f"No downloaded audio file found for {video_id!r}"
            )
        raw_path = candidates[0]

    return raw_path


def _convert_to_wav(src: Path, dst: Path) -> None:
    """Convert src audio file to 16kHz mono WAV at dst using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-ar", _FFMPEG_SAMPLE_RATE,
        "-ac", _FFMPEG_CHANNELS,
        "-f", "wav",
        str(dst),
    ]
    logger.info("Converting %s -> %s", src.name, dst.name)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise AudioDownloadError(
            f"ffmpeg conversion failed for {src.name!r}:\n{result.stderr}"
        )
