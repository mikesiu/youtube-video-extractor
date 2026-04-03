import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from .models import Job


def create_job(db: Session, video_pk: str, user_prompt: str, **kwargs) -> Job:
    job = Job(
        id=str(uuid.uuid4()),
        video_id=video_pk,
        user_prompt=user_prompt,
        status="pending",
        **kwargs,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job(db: Session, job_id: str) -> Job | None:
    return db.query(Job).filter(Job.id == job_id).first()


def update_job_status(
    db: Session, job_id: str, status: str, error_message: str | None = None
) -> Job | None:
    job = get_job(db, job_id)
    if job is None:
        return None
    job.status = status
    job.updated_at = datetime.utcnow()
    if error_message is not None:
        job.error_message = error_message
    db.commit()
    db.refresh(job)
    return job
