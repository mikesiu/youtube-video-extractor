import uuid

from sqlalchemy.orm import Session

from .models import Video


def get_video_by_video_id(db: Session, video_id: str) -> Video | None:
    return db.query(Video).filter(Video.video_id == video_id).first()


def create_video(db: Session, video_id: str, source_url: str, **kwargs) -> Video:
    video = Video(
        id=str(uuid.uuid4()),
        video_id=video_id,
        source_url=source_url,
        **kwargs,
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    return video
