"""Wall-clock timing helpers for transcription pipeline diagnostics."""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


class PipelineTimer:
    """Logs ``delta_s`` (since last mark) and ``total_s`` (since construction)."""

    __slots__ = ("_job_id", "_video_id", "_t0", "_last", "_extra")

    def __init__(
        self,
        job_id: str,
        video_id: str,
        **extra: Any,
    ) -> None:
        self._job_id = job_id
        self._video_id = video_id
        self._t0 = time.perf_counter()
        self._last = self._t0
        self._extra = extra

    def mark(self, stage: str, **fields: Any) -> None:
        now = time.perf_counter()
        total = now - self._t0
        delta = now - self._last
        self._last = now
        parts = " ".join(f"{k}={v!r}" for k, v in {**self._extra, **fields}.items())
        suffix = f" {parts}" if parts else ""
        logger.info(
            "transcription_timing job=%s video_id=%s stage=%s delta_s=%.2f total_s=%.2f%s",
            self._job_id,
            self._video_id,
            stage,
            delta,
            total,
            suffix,
        )
