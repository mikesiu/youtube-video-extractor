from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from ..config import get_settings


class Base(DeclarativeBase):
    pass


def _make_engine():
    settings = get_settings()
    connect_args = (
        {"check_same_thread": False}
        if settings.database_url.startswith("sqlite")
        else {}
    )
    return create_engine(settings.database_url, connect_args=connect_args)


engine = _make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    from . import models  # noqa: F401 — registers ORM models with Base metadata

    legacy_tables = ("jobs", "chunk_labels", "transcript_chunks", "results")
    with engine.begin() as conn:
        for name in legacy_tables:
            conn.execute(text(f"DROP TABLE IF EXISTS {name}"))

    Base.metadata.create_all(bind=engine)
