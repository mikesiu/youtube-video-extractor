"""Public ffmpeg/ffprobe wrapper utilities.

This is the authoritative implementation for all ffmpeg operations.
audio_download_service.py has its own private _convert_to_wav for historical
reasons; new code should use this module.
"""

import shutil
import subprocess
from pathlib import Path


class FfmpegError(RuntimeError):
    """Raised when an ffmpeg or ffprobe command fails."""


def require_ffmpeg() -> None:
    """Raise FileNotFoundError if ffmpeg is not on PATH."""
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg is not installed or not on PATH. "
            "Install with: sudo apt install ffmpeg  (or: brew install ffmpeg)"
        )


def convert_to_wav(
    src: Path,
    dst: Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> None:
    """Convert an audio file to a WAV file using ffmpeg.

    Args:
        src: Source audio file (any format ffmpeg supports).
        dst: Destination WAV file path.
        sample_rate: Output sample rate in Hz. Default 16000 for ASR.
        channels: Number of audio channels. Default 1 (mono) for ASR.

    Raises:
        FileNotFoundError: if ffmpeg is not on PATH.
        FfmpegError: if ffmpeg exits with a non-zero return code.
    """
    require_ffmpeg()
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-f", "wav",
        str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FfmpegError(
            f"ffmpeg conversion failed ({src.name!r} → {dst.name!r}):\n{result.stderr}"
        )


def get_audio_duration(path: Path) -> float:
    """Return the duration of an audio file in seconds using ffprobe.

    Args:
        path: Path to an audio or video file.

    Returns:
        Duration in seconds as a float.

    Raises:
        FileNotFoundError: if ffprobe is not on PATH.
        FfmpegError: if ffprobe fails or the output cannot be parsed.
    """
    if shutil.which("ffprobe") is None:
        raise FileNotFoundError(
            "ffprobe is not installed or not on PATH. "
            "It is bundled with ffmpeg — install ffmpeg."
        )
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FfmpegError(f"ffprobe failed for {path.name!r}:\n{result.stderr}")
    raw = result.stdout.strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise FfmpegError(
            f"Could not parse duration from ffprobe output {raw!r}"
        ) from exc
