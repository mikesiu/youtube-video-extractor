"""Enqueue transcription jobs on RQ."""

import logging

from redis import Redis
from rq import Queue

from ...config import get_settings
from .worker_tasks import run_transcription_job

logger = logging.getLogger(__name__)

_QUEUE_NAME = "transcription"
_JOB_TIMEOUT = 3600


def dispatch_transcription_job(job_id: str) -> None:
    settings = get_settings()
    redis_conn = Redis.from_url(settings.redis_url)
    queue = Queue(_QUEUE_NAME, connection=redis_conn)
    rq_job = queue.enqueue(
        run_transcription_job,
        job_id,
        job_timeout=_JOB_TIMEOUT,
    )
    logger.info(
        "Dispatched transcription job_id=%s rq_id=%s queue=%s",
        job_id,
        rq_job.id,
        _QUEUE_NAME,
    )
