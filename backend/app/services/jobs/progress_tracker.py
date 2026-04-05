"""Tracks job progress by writing stage name and percentage to the database.

Each pipeline stage maps to a fixed progress percentage so the frontend
always receives a monotonically increasing value.  The final stage
("persisting_result") sets status to "completed"; all earlier stages
set status to "processing".
"""

import logging

from sqlalchemy.orm import Session

from ...db import crud_jobs

logger = logging.getLogger(__name__)

# Maps each stage name to (status, progress_pct).
# Order and values are stable — do not reorder without updating the frontend.
_STAGE_MAP: dict[str, tuple[str, int]] = {
    "validating":            ("processing",  5),
    "parsing_video_id":      ("processing", 10),
    "fetching_metadata":     ("processing", 15),
    "fetching_transcript":   ("processing", 30),
    "normalizing":           ("processing", 40),
    "merging":               ("processing", 45),
    "chunking":              ("processing", 50),
    "persisting_transcript": ("processing", 55),
    "analyzing_prompt":      ("processing", 60),
    "retrieving_chunks":     ("processing", 65),
    "classifying_chunks":    ("processing", 80),
    "generating_result":     ("processing", 90),
    "persisting_result":     ("completed", 100),
}


class ProgressTracker:
    """Writes stage/progress updates and failure state to the jobs table."""

    def __init__(self, job_id: str, db: Session) -> None:
        self._job_id = job_id
        self._db = db

    def set_stage(self, stage: str) -> None:
        """Advance the job to the named stage.

        Looks up the (status, progress_pct) pair from _STAGE_MAP and persists
        it.  Unknown stage names default to status="processing" and pct=0 so
        that unexpected calls never silently break progress tracking.
        """
        status, pct = _STAGE_MAP.get(stage, ("processing", 0))
        logger.info("job=%s  stage=%-24s  pct=%3d%%", self._job_id, stage, pct)
        crud_jobs.update_job_status(
            self._db,
            self._job_id,
            status=status,
            stage=stage,
            progress_pct=pct,
        )

    def warn(self, message: str) -> None:
        """Persist a non-fatal warning for UI display.

        The job continues running; only warning_message is updated.
        """
        logger.warning("job=%s  warning: %s", self._job_id, message)
        crud_jobs.update_job_warning(self._db, self._job_id, message)

    def fail(self, short_message: str) -> None:
        """Mark the job as failed with a short error message.

        Callers should log the full traceback themselves before calling this;
        the DB stores only the short_message for UI display.
        """
        logger.error("job=%s  failed: %s", self._job_id, short_message)
        crud_jobs.update_job_status(
            self._db,
            self._job_id,
            status="failed",
            error_message=short_message,
        )
