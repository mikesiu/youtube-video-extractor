"""Resolve ASR implementation from a logical engine id."""

from __future__ import annotations

from pathlib import Path

from .base import AsrProvider, TranscriptSegment
from .whisperx_service import WhisperXAsrProvider


def get_asr_provider(engine: str) -> AsrProvider:
    key = (engine or "whisperx").strip().lower()
    if key == "sensevoice":
        from .sensevoice_service import SenseVoiceAsrProvider

        return SenseVoiceAsrProvider()
    return WhisperXAsrProvider()


def transcribe_with_asr_engine(
    engine: str,
    audio_path: Path,
    *,
    language: str | None,
) -> list[TranscriptSegment]:
    return get_asr_provider(engine).transcribe(audio_path, language=language)
