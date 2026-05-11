"""Time-sliced WAV transcription to cap memory and per-call ASR duration."""

from __future__ import annotations

import logging
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path

from ..asr.base import TranscriptSegment
from ..asr.factory import transcribe_with_asr_engine

logger = logging.getLogger(__name__)


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate() or 1
        return frames / float(rate)


def _chunk_specs(total_s: float, chunk_s: float) -> list[tuple[float, float]]:
    """Return (start_offset, duration) for each slice covering [0, total_s)."""
    if total_s <= 0:
        return []
    specs: list[tuple[float, float]] = []
    t = 0.0
    while t < total_s - 1e-9:
        dur = min(chunk_s, total_s - t)
        specs.append((t, dur))
        t += dur
    return specs


def _extract_wav_segment(src: Path, dst: Path, start_s: float, duration_s: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start_s),
        "-i",
        str(src),
        "-t",
        str(duration_s),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )


def transcribe_wav_maybe_chunked(
    asr_engine: str,
    wav_path: Path,
    *,
    max_single_duration_s: float,
    chunk_duration_s: float,
    language: str | None = None,
    work_dir: Path | None = None,
    on_chunk: Callable[[int, int], None] | None = None,
) -> tuple[list[TranscriptSegment], str | None]:
    """
    If ``wav_path`` is longer than ``max_single_duration_s``, extract consecutive
    windows of ``chunk_duration_s`` (last may be shorter), run ASR per window,
    and merge segment timestamps with each window's offset.

    Returns ``(segments, detected_language)`` where language is taken from the
    first non-empty chunk when ``language`` was None.
    """
    total = wav_duration_seconds(wav_path)
    max_single = max(1.0, float(max_single_duration_s))
    chunk_len = max(1.0, float(chunk_duration_s))

    if total <= max_single:
        segs = transcribe_with_asr_engine(asr_engine, wav_path, language=language)
        lang = language or (segs[0].language if segs else None)
        return segs, lang

    specs = _chunk_specs(total, chunk_len)
    n = len(specs)
    if n == 0:
        return [], language

    chunks_dir = work_dir or wav_path.parent / "asr_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    merged: list[TranscriptSegment] = []
    lang_out: str | None = language

    for i, (start_off, dur) in enumerate(specs):
        if on_chunk:
            on_chunk(i + 1, n)
        chunk_path = chunks_dir / f"chunk_{i:04d}.wav"
        _extract_wav_segment(wav_path, chunk_path, start_off, dur)
        hint = lang_out
        segs = transcribe_with_asr_engine(asr_engine, chunk_path, language=hint)
        if lang_out is None and segs:
            lang_out = segs[0].language
        for s in segs:
            merged.append(
                TranscriptSegment(
                    segment_id=s.segment_id,
                    start=s.start + start_off,
                    end=s.end + start_off,
                    text=s.text,
                    language=s.language,
                    speaker=s.speaker,
                    source=s.source,
                )
            )
        try:
            chunk_path.unlink(missing_ok=True)
        except OSError:
            logger.debug("chunk cleanup skip %s", chunk_path)

    merged.sort(key=lambda s: (s.start, s.end))
    return merged, lang_out
