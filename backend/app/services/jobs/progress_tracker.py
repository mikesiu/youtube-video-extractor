"""Persists transcription job stage and progress for polling clients."""

import logging

from sqlalchemy.orm import Session

from ...db import crud_jobs

logger = logging.getLogger(__name__)

# Maps pipeline stage -> (status, progress_pct). Status is always "running" until
# the service calls finalize_transcription_job (ready) or fail().
_STAGE_MAP: dict[str, tuple[str, int]] = {
    "validating": ("running", 5),
    "fetching_metadata": ("running", 15),
    "fetching_transcript": ("running", 45),
    "transcribing": ("running", 50),
    "normalizing": ("running", 70),
    "persisting_transcript": ("running", 90),
}


class ProgressTracker:
    def __init__(self, job_id: str, db: Session) -> None:
        self._job_id = job_id
        self._db = db

    def set_stage(self, stage: str) -> None:
        status, pct = _STAGE_MAP.get(stage, ("running", 0))
        logger.info("job=%s  stage=%-24s  pct=%3d%%", self._job_id, stage, pct)
        crud_jobs.update_job_status(
            self._db,
            self._job_id,
            status=status,
            stage=stage,
            progress_pct=pct,
        )

    def warn(self, message: str) -> None:
        logger.warning("job=%s  warning: %s", self._job_id, message)
        crud_jobs.update_job_warning(self._db, self._job_id, message)

    def set_asr_chunk_progress(self, chunk_index: int, total_chunks: int) -> None:
        """While ASR runs over WAV chunks, map 1..N into progress 45..69."""
        if total_chunks <= 0:
            return
        frac = min(1.0, max(0.0, chunk_index / float(total_chunks)))
        pct = 45 + int(24 * frac)
        pct = max(45, min(69, pct))
        logger.info(
            "job=%s  stage=%-24s  pct=%3d%%  chunk=%d/%d",
            self._job_id,
            "transcribing",
            pct,
            chunk_index,
            total_chunks,
        )
        crud_jobs.update_job_status(
            self._db,
            self._job_id,
            status="running",
            stage="transcribing",
            progress_pct=pct,
        )

    def fail(self, short_message: str) -> None:
        logger.error("job=%s  failed: %s", self._job_id, short_message)
        crud_jobs.update_job_status(
            self._db,
            self._job_id,
            status="failed",
            error_message=short_message,
        )
