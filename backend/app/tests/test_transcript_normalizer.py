"""Unit tests for transcript_normalizer and the ASR registry.

All tests are pure — no model loading, no network, no audio files.
faster-whisper segment objects are replaced with simple stubs.
"""

import json
from pathlib import Path

import pytest

from app.services.asr.base import ASRProvider, TranscriptSegment
from app.services.asr.dolphin_service import DolphinService
from app.services.asr.faster_whisper_service import FasterWhisperService
from app.services.asr.registry import ASR_REGISTRY, get_asr_provider
from app.services.asr.transcript_normalizer import (
    normalize_captions,
    normalize_faster_whisper,
)
from app.services.youtube.caption_service import CaptionSegment


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class _FWSeg:
    """Minimal stand-in for a faster_whisper.TranscriptionSegment."""

    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


def _cap(i: int, start: float, end: float, text: str, lang: str = "en") -> CaptionSegment:
    return CaptionSegment(
        segment_id=f"seg_{i:05d}",
        start=start,
        end=end,
        text=text,
        language=lang,
    )


# ---------------------------------------------------------------------------
# normalize_faster_whisper
# ---------------------------------------------------------------------------


def test_fw_basic_field_mapping() -> None:
    result = normalize_faster_whisper([_FWSeg(0.0, 2.5, " Hello world ")], language="en")
    assert len(result) == 1
    s = result[0]
    assert s.text == "Hello world"
    assert s.start == 0.0
    assert s.end == 2.5
    assert s.language == "en"
    assert s.speaker is None
    assert s.source == "faster_whisper"


def test_fw_skips_blank_segments() -> None:
    segs = [
        _FWSeg(0.0, 1.0, ""),
        _FWSeg(1.0, 2.0, "   "),
        _FWSeg(2.0, 3.0, "\n"),
        _FWSeg(3.0, 4.0, "Good content"),
    ]
    result = normalize_faster_whisper(segs, language="en")
    assert len(result) == 1
    assert result[0].text == "Good content"


def test_fw_segment_ids_are_sequential() -> None:
    segs = [_FWSeg(float(i), float(i + 1), f"word {i}") for i in range(4)]
    result = normalize_faster_whisper(segs, language="en")
    assert [r.segment_id for r in result] == [
        "seg_00000", "seg_00001", "seg_00002", "seg_00003"
    ]


def test_fw_custom_source_label() -> None:
    result = normalize_faster_whisper(
        [_FWSeg(0.0, 1.0, "text")], language="de", source="my_asr"
    )
    assert result[0].source == "my_asr"
    assert result[0].language == "de"


def test_fw_empty_input_returns_empty_list() -> None:
    assert normalize_faster_whisper([], language="en") == []


def test_fw_accepts_generator_input() -> None:
    def _gen():
        yield _FWSeg(0.0, 1.0, "from generator")

    result = normalize_faster_whisper(_gen(), language="en")
    assert len(result) == 1
    assert result[0].text == "from generator"


def test_fw_returns_transcript_segment_instances() -> None:
    result = normalize_faster_whisper([_FWSeg(0.0, 1.0, "test")], language="en")
    assert all(isinstance(s, TranscriptSegment) for s in result)


def test_fw_start_end_are_floats() -> None:
    # Verify coercion — faster-whisper uses floats internally but we enforce it
    result = normalize_faster_whisper([_FWSeg(0, 2, "text")], language="en")
    assert isinstance(result[0].start, float)
    assert isinstance(result[0].end, float)


# ---------------------------------------------------------------------------
# normalize_captions
# ---------------------------------------------------------------------------


def test_cap_basic_field_mapping() -> None:
    result = normalize_captions([_cap(0, 1.0, 3.5, "Caption text", lang="fr")])
    assert len(result) == 1
    s = result[0]
    assert s.text == "Caption text"
    assert s.start == 1.0
    assert s.end == 3.5
    assert s.language == "fr"
    assert s.speaker is None
    assert s.source == "youtube_captions"


def test_cap_preserves_segment_id() -> None:
    result = normalize_captions([_cap(42, 0.0, 1.0, "text")])
    assert result[0].segment_id == "seg_00042"


def test_cap_skips_blank_segments() -> None:
    segs = [_cap(0, 0.0, 1.0, ""), _cap(1, 1.0, 2.0, "real")]
    result = normalize_captions(segs)
    assert len(result) == 1
    assert result[0].text == "real"


def test_cap_empty_input_returns_empty_list() -> None:
    assert normalize_captions([]) == []


def test_cap_custom_source_label() -> None:
    result = normalize_captions([_cap(0, 0.0, 1.0, "text")], source="manual_sub")
    assert result[0].source == "manual_sub"


# ---------------------------------------------------------------------------
# ASR registry
# ---------------------------------------------------------------------------


def test_registry_has_required_keys() -> None:
    assert "faster_whisper" in ASR_REGISTRY
    assert "dolphin" in ASR_REGISTRY


def test_registry_values_are_asr_provider_subclasses() -> None:
    for key, cls in ASR_REGISTRY.items():
        assert issubclass(cls, ASRProvider), f"{key!r} is not an ASRProvider subclass"


def test_registry_faster_whisper_maps_to_correct_class() -> None:
    assert ASR_REGISTRY["faster_whisper"] is FasterWhisperService


def test_registry_dolphin_maps_to_correct_class() -> None:
    assert ASR_REGISTRY["dolphin"] is DolphinService


def test_get_asr_provider_returns_instance() -> None:
    provider = get_asr_provider("faster_whisper")
    assert isinstance(provider, FasterWhisperService)


def test_get_asr_provider_unknown_key_raises_key_error() -> None:
    with pytest.raises(KeyError, match="unknown_engine"):
        get_asr_provider("unknown_engine")


def test_get_asr_provider_error_message_lists_available() -> None:
    with pytest.raises(KeyError, match="faster_whisper"):
        get_asr_provider("nope")


# ---------------------------------------------------------------------------
# DolphinService — subprocess-based implementation
# ---------------------------------------------------------------------------


def test_dolphin_translate_raises_not_implemented() -> None:
    """Dolphin does not support translation — must raise NotImplementedError."""
    from pathlib import Path
    from unittest.mock import patch

    svc = DolphinService()
    with pytest.raises(NotImplementedError, match="does not support translation"):
        svc.transcribe(Path("audio.wav"), task="translate")


def test_dolphin_missing_audio_raises() -> None:
    """transcribe() raises FileNotFoundError for a missing audio file."""
    svc = DolphinService()
    with pytest.raises(FileNotFoundError):
        svc.transcribe(Path("/nonexistent/audio.wav"))


def test_dolphin_parse_output_segments() -> None:
    """_parse_output converts runner JSON into TranscriptSegment list."""
    svc = DolphinService()
    raw = json.dumps([
        {"segment_id": "seg_00000", "start": 0.0, "end": 3.5,
         "text": "你好世界", "language": "zh", "region": "TW", "source": "dolphin"},
        {"segment_id": "seg_00001", "start": 3.5, "end": 7.0,
         "text": "這是測試", "language": "zh", "region": "TW", "source": "dolphin"},
    ])
    segments = svc._parse_output(raw, "zh-TW")
    assert len(segments) == 2
    assert segments[0].text == "你好世界"
    assert segments[0].language == "zh-TW"
    assert segments[0].start == 0.0
    assert segments[1].end == 7.0
    assert segments[0].source == "dolphin"


def test_dolphin_parse_output_empty() -> None:
    """_parse_output returns empty list for empty JSON array."""
    svc = DolphinService()
    assert svc._parse_output("[]", None) == []


def test_dolphin_language_mapping() -> None:
    """_parse_language maps BCP-47 codes to Dolphin lang/region pairs."""
    svc = DolphinService()
    assert svc._parse_language("zh-TW") == ("zh", "TW")
    assert svc._parse_language("zh-HK") == ("zh", "HK")
    assert svc._parse_language("en") == ("en", None)
    assert svc._parse_language(None) == (None, None)


# ---------------------------------------------------------------------------
# FasterWhisperService — construction only, no model loading
# ---------------------------------------------------------------------------


def test_faster_whisper_model_not_loaded_at_init() -> None:
    svc = FasterWhisperService(model_size="base", device="cpu", compute_type="int8")
    assert svc._model is None


def test_faster_whisper_default_params() -> None:
    svc = FasterWhisperService()
    assert svc._model_size == "base"
    assert svc._device == "cpu"
    assert svc._compute_type == "int8"


def test_faster_whisper_raises_file_not_found() -> None:
    from pathlib import Path

    svc = FasterWhisperService()
    with pytest.raises(FileNotFoundError):
        svc.transcribe(Path("/nonexistent/audio.wav"))


# ---------------------------------------------------------------------------
# TranscriptSegment dataclass
# ---------------------------------------------------------------------------


def test_transcript_segment_all_fields() -> None:
    seg = TranscriptSegment(
        segment_id="seg_00000",
        start=1.0,
        end=2.5,
        text="hello",
        language="en",
        speaker=None,
        source="faster_whisper",
    )
    assert seg.segment_id == "seg_00000"
    assert seg.speaker is None
    assert seg.source == "faster_whisper"
