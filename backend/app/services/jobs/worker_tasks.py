import logging
from ...db.session import SessionLocal
from .progress_tracker import ProgressTracker

logger = logging.getLogger(__name__)


def run_extraction_job(job_id: str) -> None:
    """M0 placeholder worker.

    The legacy extraction pipeline was removed in M0. M1 will replace this
    function with the new transcription pipeline.
    """
    db = SessionLocal()
    tracker = ProgressTracker(job_id, db)
    try:
        tracker.set_stage("validating")
        tracker.fail(
            "transcription pipeline not yet implemented in this milestone"
        )
        logger.warning("job=%s queued against retired extraction worker", job_id)
    finally:
        db.close()
