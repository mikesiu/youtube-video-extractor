from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TranscriptSegment:
    segment_id: str
    start: float
    end: float
    text: str
    language: str
    speaker: str | None
    source: str


class AsrProvider(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        """Return segments in chronological order."""
