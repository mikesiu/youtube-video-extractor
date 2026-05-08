import logging
import time

from ..transcription.transcription_service import run_transcription_job as _run_pipeline

logger = logging.getLogger(__name__)


def run_transcription_job(job_id: str) -> None:
    """RQ entrypoint for the M1 transcription pipeline."""
    t0 = time.perf_counter()
    logger.info("rq_transcription_start job_id=%s", job_id)
    try:
        _run_pipeline(job_id)
    finally:
        logger.info(
            "rq_transcription_finish job_id=%s elapsed_s=%.2f",
            job_id,
            time.perf_counter() - t0,
        )
