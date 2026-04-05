"""Enqueues extraction jobs on the RQ 'extraction' queue.

The dispatcher is the only module that imports RQ and redis.  Everything else
in the job system is queue-agnostic and can be tested without a running broker.
"""

import logging

from redis import Redis
from rq import Queue

from ...config import get_settings
from .worker_tasks import run_extraction_job

logger = logging.getLogger(__name__)

_QUEUE_NAME = "extraction"
_JOB_TIMEOUT = 3600  # 1 hour — long enough for large videos with ASR


def dispatch_extraction_job(job_id: str) -> None:
    """Enqueue run_extraction_job on the extraction queue.

    Args:
        job_id: Primary key of the jobs row to process.
    """
    settings = get_settings()
    redis_conn = Redis.from_url(settings.redis_url)
    queue = Queue(_QUEUE_NAME, connection=redis_conn)
    rq_job = queue.enqueue(
        run_extraction_job,
        job_id,
        job_timeout=_JOB_TIMEOUT,
    )
    logger.info(
        "Dispatched extraction  job_id=%s  rq_id=%s  queue=%s",
        job_id,
        rq_job.id,
        _QUEUE_NAME,
    )
