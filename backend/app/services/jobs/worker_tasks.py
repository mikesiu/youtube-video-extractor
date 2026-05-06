import logging

from ..transcription.transcription_service import run_transcription_job as _run_pipeline

logger = logging.getLogger(__name__)


def run_transcription_job(job_id: str) -> None:
    """RQ entrypoint for the M1 transcription pipeline."""
    logger.info("starting transcription job_id=%s", job_id)
    _run_pipeline(job_id)
