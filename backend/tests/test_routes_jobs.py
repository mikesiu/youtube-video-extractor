"""Tests for GET /api/jobs/{job_id}.

Focused on verifying that stage, progress_pct, and warning_message are
returned correctly — the gap that caused completed jobs to show nulls.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.session import Base
from app.db import models  # noqa: F401
from app.db.models import Job, Video
from app.dependencies import get_db
from app.main import app


@pytest.fixture
def client_with_db():
    """TestClient backed by an in-memory SQLite database."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    session = Session()
    video = Video(
        id="vid-1",
        video_id="testid1234x",
        source_url="https://www.youtube.com/watch?v=testid1234x",
    )
    session.add(video)
    session.commit()
    session.close()

    yield TestClient(app), Session

    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)


def _add_job(Session, **kwargs) -> Job:
    session = Session()
    job = Job(
        id=kwargs.get("id", "job-1"),
        video_id="vid-1",
        user_prompt="Extract advice",
        output_mode="highlights_first",
        noise_filter_level="medium",
        **{k: v for k, v in kwargs.items() if k != "id"},
    )
    session.add(job)
    session.commit()
    session.close()
    return job


class TestGetJobStatusFields:
    def test_completed_job_returns_stage_and_progress_pct(self, client_with_db):
        client, Session = client_with_db
        _add_job(
            Session,
            id="job-complete",
            status="completed",
            stage="persisting_result",
            progress_pct=100,
        )

        resp = client.get("/api/jobs/job-complete")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["stage"] == "persisting_result"
        assert data["progress_pct"] == 100

    def test_in_progress_job_returns_current_stage_and_pct(self, client_with_db):
        client, Session = client_with_db
        _add_job(
            Session,
            id="job-running",
            status="processing",
            stage="classifying_chunks",
            progress_pct=80,
        )

        resp = client.get("/api/jobs/job-running")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "processing"
        assert data["stage"] == "classifying_chunks"
        assert data["progress_pct"] == 80

    def test_pending_job_returns_null_stage_and_pct(self, client_with_db):
        client, Session = client_with_db
        _add_job(Session, id="job-pending", status="pending")

        resp = client.get("/api/jobs/job-pending")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "pending"
        assert data["stage"] is None
        assert data["progress_pct"] == 0  # default from model

    def test_failed_job_returns_error_message_and_last_stage(self, client_with_db):
        client, Session = client_with_db
        _add_job(
            Session,
            id="job-failed",
            status="failed",
            stage="fetching_transcript",
            progress_pct=30,
            error_message="No captions available",
        )

        resp = client.get("/api/jobs/job-failed")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "failed"
        assert data["stage"] == "fetching_transcript"
        assert data["progress_pct"] == 30
        assert data["error_message"] == "No captions available"

    def test_warning_message_is_returned(self, client_with_db):
        client, Session = client_with_db
        _add_job(
            Session,
            id="job-warned",
            status="completed",
            stage="persisting_result",
            progress_pct=100,
            warning_message="Translation skipped",
        )

        resp = client.get("/api/jobs/job-warned")
        assert resp.status_code == 200
        data = resp.json()
        assert data["warning_message"] == "Translation skipped"

    def test_unknown_job_returns_404(self, client_with_db):
        client, _ = client_with_db
        resp = client.get("/api/jobs/nonexistent")
        assert resp.status_code == 404
