from pathlib import Path

from ...core.logging import get_logger
from .base import ASRProvider, ASRTask, TranscriptSegment
from .transcript_normalizer import normalize_faster_whisper

logger = get_logger(__name__)


class ASRError(RuntimeError):
    """Raised when a model load or transcription call fails."""


class FasterWhisperService(ASRProvider):
    """ASR provider backed by faster-whisper (CTranslate2 quantized Whisper).

    The model is lazy-loaded on the first call to transcribe() so that
    importing this module or constructing the service is always instant.
    Model weights are downloaded from Hugging Face on first use (~74 MB for
    "base", ~1.5 GB for "large-v3") and cached locally by huggingface-hub.
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model = None  # loaded lazily

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        task: ASRTask = "transcribe",
    ) -> list[TranscriptSegment]:
        """Transcribe a WAV file and return normalized segments.

        Args:
            audio_path: Path to a WAV file (16 kHz mono recommended).
            language: BCP-47 code to skip auto-detection, or None to detect.
            task: "transcribe" keeps original language; "translate" targets English.

        Returns:
            List of TranscriptSegment sorted by start time.

        Raises:
            ASRError: if model loading or transcription fails.
            FileNotFoundError: if audio_path does not exist.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self._ensure_model_loaded()

        logger.info(
            "Transcribing %s (language=%s, task=%s, model=%s)",
            audio_path.name,
            language or "auto-detect",
            task,
            self._model_size,
        )

        try:
            segments_iter, info = self._model.transcribe(
                str(audio_path),
                language=language,
                task=task,
                beam_size=5,
            )
        except Exception as exc:
            raise ASRError(
                f"Transcription failed for {audio_path.name!r}: {exc}"
            ) from exc

        detected_language = info.language
        logger.info(
            "Transcription complete — language=%s (p=%.3f)",
            detected_language,
            info.language_probability,
        )

        return normalize_faster_whisper(segments_iter, language=detected_language)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ASRError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s",
            self._model_size,
            self._device,
            self._compute_type,
        )
        try:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
        except Exception as exc:
            raise ASRError(
                f"Failed to load faster-whisper model {self._model_size!r} "
                f"on device={self._device!r}: {exc}"
            ) from exc

        logger.info("faster-whisper model ready")
