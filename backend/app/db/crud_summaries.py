import json
import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from .models import Summary


def find_cached_summary(
    db: Session,
    *,
    transcript_id: str,
    model_id: str,
    prompt_version: str,
    is_truncated: bool,
) -> Summary | None:
    return (
        db.query(Summary)
        .filter(
            Summary.transcript_id == transcript_id,
            Summary.model_id == model_id,
            Summary.prompt_version == prompt_version,
            Summary.is_truncated == is_truncated,
        )
        .first()
    )


def create_summary(
    db: Session,
    *,
    transcript_id: str,
    model_id: str,
    prompt_version: str,
    is_truncated: bool,
    content: str,
    token_usage: dict | None,
) -> Summary:
    row = Summary(
        id=str(uuid.uuid4()),
        transcript_id=transcript_id,
        model_id=model_id,
        prompt_version=prompt_version,
        is_truncated=is_truncated,
        content=content,
        token_usage_json=json.dumps(token_usage) if token_usage else None,
        created_at=datetime.utcnow(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_summary(db: Session, summary_id: str) -> Summary | None:
    return db.query(Summary).filter(Summary.id == summary_id).first()
