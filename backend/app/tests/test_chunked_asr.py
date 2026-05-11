import struct
import wave
from pathlib import Path
from unittest.mock import patch

from app.services.asr.base import TranscriptSegment
from app.services.transcription import chunked_asr


def _write_silence_wav(path: Path, *, duration_s: float, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(duration_s * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        silence = struct.pack("<h", 0)
        w.writeframes(silence * nframes)


def test_wav_duration_seconds(tmp_path: Path) -> None:
    p = tmp_path / "a.wav"
    _write_silence_wav(p, duration_s=2.5)
    assert abs(chunked_asr.wav_duration_seconds(p) - 2.5) < 0.05


def test_transcribe_single_call_when_under_max(tmp_path: Path) -> None:
    wav = tmp_path / "short.wav"
    _write_silence_wav(wav, duration_s=5.0)
    fake = [
        TranscriptSegment(
            segment_id="a",
            start=0.0,
            end=1.0,
            text="hello",
            language="en",
            speaker=None,
            source="whisperx",
        )
    ]
    with patch.object(chunked_asr, "transcribe_with_asr_engine", return_value=fake) as m:
        segs, lang = chunked_asr.transcribe_wav_maybe_chunked(
            "whisperx",
            wav,
            max_single_duration_s=600.0,
            chunk_duration_s=600.0,
            language=None,
            work_dir=tmp_path / "wd",
        )
    m.assert_called_once()
    assert segs == fake
    assert lang == "en"


def test_transcribe_chunked_offsets_and_language_hint(tmp_path: Path) -> None:
    wav = tmp_path / "long.wav"
    _write_silence_wav(wav, duration_s=4.0)

    def fake_extract(_src: Path, dst: Path, _start_s: float, duration_s: float) -> None:
        _write_silence_wav(dst, duration_s=min(duration_s, 0.25))

    def fake_transcribe(engine: str, path: Path, *, language: str | None) -> list[TranscriptSegment]:
        # Two chunks in test: names chunk_0000.wav and chunk_0001.wav from implementation
        name = path.name
        if "0000" in name:
            return [
                TranscriptSegment(
                    segment_id="1",
                    start=0.0,
                    end=0.5,
                    text="a",
                    language="en",
                    speaker=None,
                    source="whisperx",
                )
            ]
        return [
            TranscriptSegment(
                segment_id="2",
                start=0.0,
                end=0.5,
                text="b",
                language="en",
                speaker=None,
                source="whisperx",
            )
        ]

    chunks_seen: list[tuple[int, int]] = []

    def on_chunk(i: int, n: int) -> None:
        chunks_seen.append((i, n))

    with patch.object(
        chunked_asr, "_extract_wav_segment", side_effect=fake_extract
    ), patch.object(chunked_asr, "transcribe_with_asr_engine", side_effect=fake_transcribe):
        segs, lang = chunked_asr.transcribe_wav_maybe_chunked(
            "whisperx",
            wav,
            max_single_duration_s=2.0,
            chunk_duration_s=2.0,
            language=None,
            work_dir=tmp_path / "wd",
            on_chunk=on_chunk,
        )

    assert lang == "en"
    assert len(segs) == 2
    assert abs(segs[0].start - 0.0) < 1e-6
    assert abs(segs[1].start - 2.0) < 1e-6
    assert chunks_seen == [(1, 2), (2, 2)]
