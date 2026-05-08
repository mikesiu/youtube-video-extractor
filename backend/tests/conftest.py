"""Top-level pytest fixtures shared across all tests."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base
from app.db import models  # noqa: F401 — registers all ORM models with Base.metadata


@pytest.fixture
def db_session_factory():
    """In-memory SQLite session factory.

    Uses StaticPool so all connections share one in-memory database.  This
    means a session closed by the worker can be re-opened by the test for
    assertions without losing the data.

    Yields the sessionmaker (callable) rather than a single session so tests
    can open multiple sessions (seed, run, assert).
    """
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield factory
    Base.metadata.drop_all(engine)
