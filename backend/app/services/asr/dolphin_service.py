"""Dolphin ASR provider.

Runs the Dolphin model in an isolated virtual environment (.venv-dolphin)
via subprocess to avoid the numpy<1.24 / espnet dependency conflict with
the main application environment.

The runner script (backend/scripts/dolphin_runner.py) outputs a JSON array
of segment objects to stdout; this service parses that into TranscriptSegment.

Language/region mapping:
    BCP-47 "zh-TW" → lang_sym="zh", region_sym="TW"
    BCP-47 "zh-HK" → lang_sym="zh", region_sym="HK"
    BCP-47 "en"    → lang_sym="en", region_sym=None  (Dolphin auto-selects region)
    None           → auto-detect

Translation task is not supported by Dolphin — pass task="transcribe" only.
"""

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

from ...config import get_settings
from .base import ASRProvider, ASRTask, TranscriptSegment

logger = logging.getLogger(__name__)

# Maps BCP-47 codes to (lang_sym, region_sym) Dolphin expects
_LANG_MAP: dict[str, tuple[str, Optional[str]]] = {
    "zh-TW": ("zh", "TW"),
    "zh-HK": ("zh", "HK"),
    "zh-CN": ("zh", "CN"),
    "zh":    ("zh", None),
    "en":    ("en", None),
    "ja":    ("ja", None),
    "ko":    ("ko", None),
}


def _resolve_python(venv_python: str) -> str:
    """Resolve relative venv python path against the backend directory."""
    if os.path.isabs(venv_python):
        return venv_python
    backend_dir = Path(__file__).resolve().parents[3]
    return str(backend_dir / venv_python)


def _resolve_script(script_path: str) -> str:
    """Resolve relative runner script path against the backend directory."""
    if os.path.isabs(script_path):
        return script_path
    backend_dir = Path(__file__).resolve().parents[3]
    return str(backend_dir / script_path)


class DolphinService(ASRProvider):
    """ASR provider backed by Dolphin running in an isolated venv subprocess.

    Supports 40 Eastern languages including Traditional Chinese (zh-TW).
    Does not support translation tasks — use faster-whisper for those.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        **kwargs,
    ) -> None:
        self._model_size = model_size
        self._device = device

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        task: ASRTask = "transcribe",
    ) -> list[TranscriptSegment]:
        """Transcribe audio using Dolphin via subprocess.

        Args:
            audio_path: Path to a WAV file.
            language: BCP-47 language code (e.g. "zh-TW", "en") or None to auto-detect.
            task: Only "transcribe" is supported. "translate" raises NotImplementedError.

        Returns:
            List of TranscriptSegment in chronological order.

        Raises:
            NotImplementedError: if task="translate" is requested.
            RuntimeError: if the subprocess fails or returns invalid output.
        """
        if task == "translate":
            raise NotImplementedError(
                "Dolphin does not support translation. "
                "Use asr_engine='faster_whisper' for translation tasks."
            )

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        settings = get_settings()
        python = _resolve_python(settings.dolphin_venv_python)
        script = _resolve_script(settings.dolphin_runner_script)
        model_dir = os.path.expanduser(settings.dolphin_model_dir)

        lang_sym, region_sym = self._parse_language(language)

        cmd = [
            python, script,
            "--audio", str(audio_path),
            "--model_dir", model_dir,
            "--model_size", self._model_size,
            "--device", self._device,
        ]
        if lang_sym:
            cmd += ["--lang", lang_sym]
        if region_sym:
            cmd += ["--region", region_sym]

        logger.info(
            "Running Dolphin subprocess  audio=%s  lang=%s  region=%s  model=%s",
            audio_path.name, lang_sym, region_sym, self._model_size,
        )

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Dolphin subprocess timed out after 600 seconds")

        if proc.returncode != 0:
            raise RuntimeError(
                f"Dolphin subprocess failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}"
            )

        if proc.stderr:
            logger.debug("Dolphin stderr: %s", proc.stderr[-1000:])

        return self._parse_output(proc.stdout, language)

    def _parse_language(self, language: str | None) -> tuple[str | None, str | None]:
        if language is None:
            return None, None
        entry = _LANG_MAP.get(language)
        if entry:
            return entry
        # Plain language code without region — pass as lang only
        return language, None

    def _parse_output(
        self,
        stdout: str,
        original_language: str | None,
    ) -> list[TranscriptSegment]:
        stdout = stdout.strip()
        if not stdout:
            logger.warning("Dolphin returned empty output")
            return []

        try:
            raw = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Dolphin returned invalid JSON: {exc}\nOutput: {stdout[:500]}")

        segments: list[TranscriptSegment] = []
        for item in raw:
            text = item.get("text", "").strip()
            if not text:
                continue

            lang = item.get("language") or (original_language or "").split("-")[0] or "und"
            region = item.get("region", "")
            bcp47 = f"{lang}-{region}" if region else lang

            segments.append(
                TranscriptSegment(
                    segment_id=item["segment_id"],
                    start=float(item["start"]),
                    end=float(item["end"]),
                    text=text,
                    language=bcp47,
                    speaker=None,
                    source="dolphin",
                )
            )

        logger.info("Dolphin produced %d segment(s)", len(segments))
        return segments
