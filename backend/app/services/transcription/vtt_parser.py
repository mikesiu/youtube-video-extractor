"""Parse WebVTT / YouTube auto-caption files into (start, end, text) segments."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TS = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(\d{2}):(\d{2}):(\d{2})\.(\d{3})"
)


def _ts_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


@dataclass
class VttCue:
    start: float
    end: float
    text: str


def _normalize_cue_text(s: str) -> str:
    return " ".join(s.split())


def _is_strict_prefix_extension(shorter: str, longer: str) -> bool:
    """True if longer is a strict extension of shorter (YouTube rolling captions)."""
    a = _normalize_cue_text(shorter).casefold()
    b = _normalize_cue_text(longer).casefold()
    if not a or len(b) <= len(a):
        return False
    return b.startswith(a)


def dedupe_rolling_vtt_cues(cues: list[VttCue]) -> list[VttCue]:
    """Drop partial cues when a later cue completes the same rolling phrase.

    Auto-generated VTT often repeats an accumulating prefix; we keep one cue per
    phrase using the earliest start time and the final (longest) text and end time.
    """
    result: list[VttCue] = []
    for cue in cues:
        start = cue.start
        while result and _is_strict_prefix_extension(result[-1].text, cue.text):
            start = result[-1].start
            result.pop()
        result.append(VttCue(start=start, end=cue.end, text=cue.text))
    return result


def parse_vtt(content: str) -> list[VttCue]:
    cues: list[VttCue] = []
    lines = content.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("WEBVTT") or line == "" or line.isdigit():
            i += 1
            continue
        m = _TS.match(line)
        if not m:
            i += 1
            continue
        start = _ts_to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _ts_to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1
        text_parts: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            text_parts.append(lines[i].strip())
            i += 1
        text = " ".join(text_parts)
        text = re.sub(r"<[^>]+>", "", text).strip()
        if text:
            cues.append(VttCue(start=start, end=end, text=text))
        i += 1
    return dedupe_rolling_vtt_cues(cues)
