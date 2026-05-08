"""Utilities for converting between seconds and hh:mm:ss timecodes."""

import re

_TIMECODE_RE = re.compile(
    r"^(?P<h>\d{2,}):(?P<m>\d{2}):(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?$"
)


def seconds_to_timecode(seconds: float, include_ms: bool = False) -> str:
    """Convert a duration in seconds to an hh:mm:ss[.mmm] string.

    Uses integer millisecond arithmetic to avoid floating-point rounding
    surprises around values like 59.999 or 3600.0.

    Args:
        seconds: Non-negative duration in seconds.
        include_ms: If True, appends milliseconds as .mmm.

    Returns:
        Formatted string, e.g. "00:02:31" or "00:02:31.500".
    """
    if seconds < 0:
        seconds = 0.0

    total_ms = round(seconds * 1000)
    ms = total_ms % 1000
    total_secs = total_ms // 1000
    h = total_secs // 3600
    m = (total_secs % 3600) // 60
    s = total_secs % 60

    base = f"{h:02d}:{m:02d}:{s:02d}"
    return f"{base}.{ms:03d}" if include_ms else base


def timecode_to_seconds(tc: str) -> float:
    """Parse an hh:mm:ss[.mmm] timecode string to seconds.

    Args:
        tc: Timecode string, e.g. "01:02:03" or "01:02:03.500".

    Returns:
        Duration in seconds as a float.

    Raises:
        ValueError: if the string does not match the expected format or
                    contains out-of-range values.
    """
    tc = tc.strip()
    match = _TIMECODE_RE.match(tc)
    if not match:
        raise ValueError(
            f"Invalid timecode format {tc!r}. Expected hh:mm:ss or hh:mm:ss.mmm"
        )

    h = int(match.group("h"))
    m = int(match.group("m"))
    s = int(match.group("s"))
    raw_ms = match.group("ms") or "0"
    # Pad or truncate to 3 digits so "5" → 500 ms, "50" → 500 ms, "500" → 500 ms
    ms = int(raw_ms.ljust(3, "0")[:3])

    if m >= 60:
        raise ValueError(f"Minutes out of range (0–59) in timecode {tc!r}")
    if s >= 60:
        raise ValueError(f"Seconds out of range (0–59) in timecode {tc!r}")

    return h * 3600.0 + m * 60.0 + s + ms / 1000.0
