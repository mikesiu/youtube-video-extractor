from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# The only task types Whisper / Dolphin support
ASRTask = Literal["transcribe", "translate"]


@dataclass
class TranscriptSegment:
    """Canonical normalized segment shape produced by all ASR providers.

    This is the single type that flows through the rest of the pipeline.
    Every provider's raw output must be converted to this shape by
    transcript_normalizer before leaving the ASR layer.
    """

    segment_id: str
    start: float          # seconds from audio start
    end: float            # seconds from audio start
    text: str
    language: str         # BCP-47 code, e.g. "en", "de"
    speaker: str | None   # None until speaker diarization is added
    source: str           # e.g. "faster_whisper", "youtube_captions", "dolphin"


class ASRProvider(ABC):
    """Abstract base class for all ASR providers."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        task: ASRTask = "transcribe",
    ) -> list[TranscriptSegment]:
        """Transcribe audio and return normalized segments.

        Args:
            audio_path: Path to a WAV file (16kHz mono recommended).
            language: BCP-47 language code, or None to auto-detect.
            task: "transcribe" keeps original language; "translate" targets English.

        Returns:
            List of TranscriptSegment in chronological order.
        """
