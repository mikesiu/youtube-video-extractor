import uuid

from sqlalchemy.orm import Session

from .models import Result


def create_result(db: Session, job_id: str, **kwargs) -> Result:
    result = Result(
        id=str(uuid.uuid4()),
        job_id=job_id,
        **kwargs,
    )
    db.add(result)
    db.commit()
    db.refresh(result)
    return result


def get_result_by_job_id(db: Session, job_id: str) -> Result | None:
    return db.query(Result).filter(Result.job_id == job_id).first()
