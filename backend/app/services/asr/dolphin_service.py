from pathlib import Path

from .base import ASRProvider, ASRTask, TranscriptSegment


class DolphinService(ASRProvider):
    """Placeholder for the Dolphin ASR provider.

    # TODO: Implement Dolphin ASR integration (Phase 3 extension).
    # Dolphin is a streaming-capable ASR system. When implemented, this
    # class should follow the same ASRProvider interface and pass its
    # output through transcript_normalizer.normalize_faster_whisper
    # (or a Dolphin-specific normalizer) before returning.
    """

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        task: ASRTask = "transcribe",
    ) -> list[TranscriptSegment]:
        raise NotImplementedError(
            "Dolphin ASR is not yet implemented. "
            "Use asr_engine='faster_whisper' instead."
        )
