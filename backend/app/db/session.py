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


def _sqlite_add_missing_columns(conn) -> None:
    """Lightweight additive migrations for local SQLite (no Alembic in MVP)."""
    dialect = conn.dialect.name
    if dialect != "sqlite":
        return
    rows = conn.execute(text("PRAGMA table_info(transcription_jobs)")).fetchall()
    col_names = {row[1] for row in rows}
    if "asr_engine" not in col_names:
        conn.execute(
            text(
                "ALTER TABLE transcription_jobs "
                "ADD COLUMN asr_engine VARCHAR DEFAULT 'whisperx'"
            )
        )
    vcols = {row[1] for row in conn.execute(text("PRAGMA table_info(videos)")).fetchall()}
    if "source_kind" not in vcols:
        conn.execute(
            text(
                "ALTER TABLE videos ADD COLUMN source_kind VARCHAR DEFAULT 'youtube'"
            )
        )


def init_db() -> None:
    from . import models  # noqa: F401 — registers ORM models with Base metadata

    legacy_tables = ("jobs", "chunk_labels", "transcript_chunks", "results")
    with engine.begin() as conn:
        for name in legacy_tables:
            conn.execute(text(f"DROP TABLE IF EXISTS {name}"))

    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        _sqlite_add_missing_columns(conn)
