"""ffprobe helpers for uploaded media."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def probe_media_duration_seconds(path: Path) -> float | None:
    """Return container duration in seconds, or None if ffprobe fails."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        logger.warning("ffprobe duration failed path=%s err=%s", path, exc)
        return None
    line = (proc.stdout or "").strip().splitlines()
    if not line:
        return None
    try:
        return float(line[0])
    except ValueError:
        return None
