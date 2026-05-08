from app.services.transcription.vtt_parser import (
    VttCue,
    dedupe_rolling_vtt_cues,
    parse_vtt,
)


def test_parse_vtt_dedupes_rolling_prefix_chain() -> None:
    vtt = """WEBVTT

00:00:01.000 --> 00:00:02.000
This is

00:00:02.000 --> 00:00:03.000
This is a

00:00:03.000 --> 00:00:05.000
This is a complete sentence.
"""
    cues = parse_vtt(vtt)
    assert len(cues) == 1
    assert cues[0].text == "This is a complete sentence."
    assert cues[0].start == 1.0
    assert cues[0].end == 5.0


def test_parse_vtt_keeps_distinct_adjacent_sentences() -> None:
    vtt = """WEBVTT

00:00:01.000 --> 00:00:02.000
First line.

00:00:02.500 --> 00:00:04.000
Second topic.
"""
    cues = parse_vtt(vtt)
    assert len(cues) == 2
    assert cues[0].text == "First line."
    assert cues[1].text == "Second topic."


def test_parse_vtt_keeps_repeated_identical_lines() -> None:
    """Strict-prefix dedupe must not collapse repeated lyrics/chants."""
    vtt = """WEBVTT

00:00:01.000 --> 00:00:02.000
Na na na

00:00:02.000 --> 00:00:03.000
Na na na
"""
    cues = parse_vtt(vtt)
    assert len(cues) == 2


def test_dedupe_multi_hop_prefix() -> None:
    cues = dedupe_rolling_vtt_cues(
        [
            VttCue(0.0, 1.0, "a"),
            VttCue(1.0, 2.0, "a b"),
            VttCue(2.0, 4.0, "a b c"),
        ]
    )
    assert cues == [VttCue(0.0, 4.0, "a b c")]
