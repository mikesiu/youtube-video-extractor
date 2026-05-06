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
    return cues
