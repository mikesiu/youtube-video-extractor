"""WhisperX ASR with VAD chunking and word-level alignment."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from ...config import get_settings
from .base import AsrProvider, TranscriptSegment
from .repetition import limit_decode_repetition, suppress_repetition_loop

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

        wav_bytes = audio_path.stat().st_size if audio_path.is_file() else 0
        logger.info(
            "whisperx_start audio=%s bytes=%d device=%s model=%s compute=%s vad=%s",
            audio_path.name,
            wav_bytes,
            device,
            model_name,
            compute_type,
            primary_vad,
        )

        t0 = time.perf_counter()
        audio = whisperx.load_audio(str(audio_path))
        logger.info("whisperx_load_audio done elapsed_s=%.2f", time.perf_counter() - t0)

        t1 = time.perf_counter()
        model = _load_whisperx_model(
            whisperx,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            language=language,
            primary_vad=primary_vad,
            chunk_size=chunk_size,
        )
        logger.info(
            "whisperx_load_model done elapsed_s=%.2f (first job may download weights)",
            time.perf_counter() - t1,
        )

        limit_decode_repetition(
            model,
            no_repeat_ngram_size=settings.whisperx_no_repeat_ngram_size,
            repetition_penalty=settings.whisperx_repetition_penalty,
        )

        t2 = time.perf_counter()
        result = model.transcribe(
            audio,
            batch_size=batch_size,
            chunk_size=chunk_size,
            language=language,
        )
        raw_segments = result.get("segments") or []
        kept_segments = []
        for seg in raw_segments:
            cleaned = suppress_repetition_loop(seg.get("text") or "")
            if not cleaned:
                logger.info(
                    "whisperx dropped repetition loop start=%.2f end=%.2f",
                    float(seg.get("start") or 0),
                    float(seg.get("end") or 0),
                )
                continue
            kept_segments.append({**seg, "text": cleaned})
        result["segments"] = kept_segments
        logger.info(
            "whisperx_transcribe done elapsed_s=%.2f raw_segments=%d kept_segments=%d",
            time.perf_counter() - t2,
            len(raw_segments),
            len(kept_segments),
        )
        if not kept_segments:
            return []

        align_language = result.get("language") or language or "en"
        align_name = settings.whisperx_align_model.strip() or None
        t3 = time.perf_counter()
        align_model, align_meta = whisperx.load_align_model(
            language_code=align_language,
            device=device,
            model_name=align_name,
        )
        logger.info(
            "whisperx_load_align_model done lang=%s elapsed_s=%.2f",
            align_language,
            time.perf_counter() - t3,
        )

        t4 = time.perf_counter()
        aligned = whisperx.align(
            result["segments"],
            align_model,
            align_meta,
            audio,
            device,
            return_char_alignments=False,
        )
        logger.info(
            "whisperx_align done elapsed_s=%.2f aligned_segments=%d total_elapsed_s=%.2f",
            time.perf_counter() - t4,
            len(aligned.get("segments") or []),
            time.perf_counter() - t0,
        )

        out: list[TranscriptSegment] = []
        for seg in aligned.get("segments", []):
            text = suppress_repetition_loop(seg.get("text") or "")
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
    settings = get_settings()
    vad_options = {"chunk_size": chunk_size}
    asr_options = {
        # WhisperX already defaults this False; keep explicit against older forks.
        "condition_on_previous_text": False,
        "no_repeat_ngram_size": settings.whisperx_no_repeat_ngram_size,
        "repetition_penalty": settings.whisperx_repetition_penalty,
    }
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
                asr_options=asr_options,
                language=language,
            )
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "whisperx load_model failed vad_method=%s: %s", vad_method, exc
            )
    assert last_exc is not None
    raise last_exc
