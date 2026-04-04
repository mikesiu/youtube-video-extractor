from dataclasses import dataclass
from pathlib import Path

from ...core.logging import get_logger

logger = get_logger(__name__)


class LanguageDetectionError(RuntimeError):
    """Raised when language detection fails."""


@dataclass
class LanguageDetectionResult:
    language: str      # BCP-47 code, e.g. "en", "de", "fr"
    probability: float  # model confidence, 0.0–1.0


def detect_language(
    audio_path: Path,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
) -> LanguageDetectionResult:
    """Detect the spoken language in an audio file using faster-whisper.

    Runs a quick single-pass transcription with beam_size=1 and reads the
    language prediction from the result. Intended as a pre-check before
    choosing a transcription path in the job pipeline (Phase 7).

    Args:
        audio_path: Path to an audio file (WAV 16 kHz mono recommended).
        model_size: Whisper model size. "base" is fast and sufficient for
                    language detection; use "small" or larger for accuracy.
        device: "cpu" or "cuda".
        compute_type: CTranslate2 quantization, e.g. "int8", "float16".

    Returns:
        LanguageDetectionResult with language code and model confidence.

    Raises:
        FileNotFoundError: if audio_path does not exist.
        LanguageDetectionError: if the model fails to load or run.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise LanguageDetectionError(
            "faster-whisper is not installed. Run: pip install faster-whisper"
        ) from exc

    logger.info(
        "Detecting language for %s (model=%s)", audio_path.name, model_size
    )

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        raise LanguageDetectionError(
            f"Failed to load model for language detection: {exc}"
        ) from exc

    try:
        # beam_size=1 is cheapest; language=None forces detection
        _, info = model.transcribe(str(audio_path), beam_size=1, language=None)
    except Exception as exc:
        raise LanguageDetectionError(
            f"Language detection inference failed for {audio_path.name!r}: {exc}"
        ) from exc

    logger.info(
        "Language detected: %s (probability=%.3f)", info.language, info.language_probability
    )
    return LanguageDetectionResult(
        language=info.language,
        probability=float(info.language_probability),
    )
