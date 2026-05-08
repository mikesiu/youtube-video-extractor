"""Centralised path construction for all on-disk artifacts."""

from pathlib import Path


def audio_wav_path(video_id: str, cache_dir: Path) -> Path:
    """Return the expected path of the converted WAV file for a video."""
    return cache_dir / f"{video_id}.wav"


def audio_raw_path(video_id: str, ext: str, cache_dir: Path) -> Path:
    """Return the expected path of an intermediate (pre-conversion) audio file."""
    return cache_dir / f"{video_id}.{ext}"


def transcript_dir(base_dir: Path) -> Path:
    """Return the directory used to cache transcript JSON artifacts."""
    return base_dir / "transcripts"
