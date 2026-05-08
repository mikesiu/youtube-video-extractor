"""SenseVoice ASR via FunASR (multilingual; strong zh/yue support)."""

from __future__ import annotations

import logging
import re
import time
import uuid
import wave
from pathlib import Path
from typing import Callable

from ...config import get_settings
from .base import AsrProvider, TranscriptSegment

logger = logging.getLogger(__name__)

_LANG_TAG_RE = re.compile(r"<\|[a-z]{2,3}\|>")
_SENTENCE_END_MARKS = {"。", "！", "？", ".", "!", "?"}
_CHAR_GAP_SPLIT_SECONDS = 1.0


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate() or 1
        return frames / float(rate)


def _guess_language_from_text(text: str) -> str:
    m = _LANG_TAG_RE.search(text)
    if not m:
        return "auto"
    inner = m.group(0)[2:-2]
    if inner in ("zh", "yue", "en", "ja", "ko"):
        return inner
    return "auto"


def _segments_from_result_item(
    item: dict,
    *,
    audio_duration: float,
    language_hint: str | None,
    postprocess_text: Callable[[str], str] | None = None,
) -> list[TranscriptSegment]:
    words = item.get("words")
    timestamps = item.get("timestamp")
    if (
        isinstance(words, list)
        and isinstance(timestamps, list)
        and len(words) == len(timestamps)
        and words
    ):
        out: list[TranscriptSegment] = []
        lang = language_hint or _guess_language_from_text(item.get("text", ""))
        if lang == "auto":
            lang = "zh"
        current_text: list[str] = []
        current_start_s: float | None = None
        current_end_s: float | None = None

        def _finalize_chunk() -> None:
            nonlocal current_text, current_start_s, current_end_s
            if not current_text or current_start_s is None or current_end_s is None:
                return
            text = "".join(current_text).strip()
            if postprocess_text:
                text = postprocess_text(text).strip()
            text = _LANG_TAG_RE.sub("", text).strip()
            if text:
                out.append(
                    TranscriptSegment(
                        segment_id=str(uuid.uuid4()),
                        start=current_start_s,
                        end=current_end_s,
                        text=text,
                        language=lang,
                        speaker=None,
                        source="sensevoice",
                    )
                )
            current_text = []
            current_start_s = None
            current_end_s = None

        for i, word in enumerate(words):
            ts = timestamps[i]
            if not isinstance(ts, (list, tuple)) or len(ts) < 2:
                continue
            start_ms, end_ms = float(ts[0]), float(ts[1])
            text = (word or "").strip()
            if not text:
                continue
            start_s = start_ms / 1000.0
            end_s = end_ms / 1000.0

            if (
                current_end_s is not None
                and start_s - current_end_s > _CHAR_GAP_SPLIT_SECONDS
            ):
                _finalize_chunk()

            if current_start_s is None:
                current_start_s = start_s
            current_end_s = end_s
            current_text.append(text)

            if any(text.endswith(mark) for mark in _SENTENCE_END_MARKS):
                _finalize_chunk()

        _finalize_chunk()
        if out:
            return out

    raw_text = (item.get("text") or "").strip()
    if postprocess_text:
        raw_text = postprocess_text(raw_text).strip()
    raw_text = _LANG_TAG_RE.sub("", raw_text).strip()
    if not raw_text:
        return []

    lang = language_hint or _guess_language_from_text(item.get("text", ""))
    if lang == "auto":
        lang = "zh"
    duration = audio_duration if audio_duration > 0 else 1.0
    return [
        TranscriptSegment(
            segment_id=str(uuid.uuid4()),
            start=0.0,
            end=duration,
            text=raw_text,
            language=lang,
            speaker=None,
            source="sensevoice",
        )
    ]


class SenseVoiceAsrProvider(AsrProvider):
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        postprocess_text = None
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "The 'torch' package is required for SenseVoice. "
                "Install backend dependencies (see backend/requirements.txt)."
            ) from exc

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "The 'funasr' package is required for SenseVoice. "
                "Install backend dependencies (see backend/requirements.txt)."
            ) from exc
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess
        except ImportError:
            rich_transcription_postprocess = None  # type: ignore[assignment]
        postprocess_text = rich_transcription_postprocess

        settings = get_settings()
        audio_duration = _wav_duration_seconds(audio_path)
        wav_bytes = audio_path.stat().st_size if audio_path.is_file() else 0
        logger.info(
            "sensevoice_start audio=%s bytes=%d duration_s=%.2f model=%s device=%s",
            audio_path.name,
            wav_bytes,
            audio_duration,
            settings.sensevoice_model_id,
            settings.sensevoice_device,
        )

        t_all = time.perf_counter()
        t_load = time.perf_counter()
        torch.set_num_threads(1)
        model = AutoModel(
            model=settings.sensevoice_model_id,
            trust_remote_code=True,
            disable_update=True,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device=settings.sensevoice_device,
        )
        logger.info(
            "sensevoice_automodel_init elapsed_s=%.2f (first run may download checkpoints)",
            time.perf_counter() - t_load,
        )

        lang_kw = language or "auto"
        if lang_kw not in ("zh", "en", "yue", "ja", "ko", "auto", "nospeech"):
            lang_kw = "auto"

        gen_kw = dict(
            input=str(audio_path),
            cache={},
            language=lang_kw,
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        try:
            t1 = time.perf_counter()
            res = model.generate(**gen_kw, output_timestamp=True)
        except TypeError:
            logger.info("SenseVoice generate without output_timestamp")
            t1 = time.perf_counter()
            res = model.generate(**gen_kw)
        logger.info(
            "sensevoice_generate elapsed_s=%.2f sensevoice_total_s=%.2f",
            time.perf_counter() - t1,
            time.perf_counter() - t_all,
        )

        if not res or not isinstance(res[0], dict):
            logger.warning("Unexpected SenseVoice result shape")
            return []

        return _segments_from_result_item(
            res[0],
            audio_duration=audio_duration,
            language_hint=language,
            postprocess_text=postprocess_text,
        )
