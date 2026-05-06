"""WhisperX ASR with VAD chunking and word-level alignment."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from ...config import get_settings
from .base import AsrProvider, TranscriptSegment

logger = logging.getLogger(__name__)


class WhisperXAsrProvider(AsrProvider):
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        import whisperx

        settings = get_settings()
        device = settings.whisperx_device
        compute_type = settings.whisperx_compute_type
        if device == "cpu":
            compute_type = "int8"

        batch_size = settings.whisperx_batch_size
        chunk_size = settings.whisperx_chunk_size
        model_name = settings.whisperx_model_size
        primary_vad = settings.whisperx_vad_method

        audio = whisperx.load_audio(str(audio_path))
        model = _load_whisperx_model(
            whisperx,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            language=language,
            primary_vad=primary_vad,
            chunk_size=chunk_size,
        )
        result = model.transcribe(
            audio,
            batch_size=batch_size,
            chunk_size=chunk_size,
            language=language,
        )
        align_language = result.get("language") or language or "en"
        align_name = settings.whisperx_align_model.strip() or None
        align_model, align_meta = whisperx.load_align_model(
            language_code=align_language,
            device=device,
            model_name=align_name,
        )
        aligned = whisperx.align(
            result["segments"],
            align_model,
            align_meta,
            audio,
            device,
            return_char_alignments=False,
        )

        out: list[TranscriptSegment] = []
        for seg in aligned.get("segments", []):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            out.append(
                TranscriptSegment(
                    segment_id=str(uuid.uuid4()),
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=text,
                    language=str(align_language),
                    speaker=None,
                    source="whisperx",
                )
            )
        return out


def _load_whisperx_model(
    whisperx,
    *,
    model_name: str,
    device: str,
    compute_type: str,
    language: str | None,
    primary_vad: str,
    chunk_size: int,
):
    vad_options = {"chunk_size": chunk_size}
    methods = [primary_vad]
    if primary_vad != "silero":
        methods.append("silero")

    last_exc: Exception | None = None
    for vad_method in methods:
        try:
            return whisperx.load_model(
                model_name,
                device,
                compute_type=compute_type,
                vad_method=vad_method,
                vad_options=vad_options,
                language=language,
            )
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "whisperx load_model failed vad_method=%s: %s", vad_method, exc
            )
    assert last_exc is not None
    raise last_exc
