from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base
from app.db import models  # noqa: F401
from app.dependencies import get_db
from app.main import app


@pytest.fixture
def client_override_db():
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
    yield TestClient(app), Session
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)


@patch("app.api.routes_transcripts.dispatch_transcription_job")
def test_post_transcripts_queues_job(mock_dispatch, client_override_db):
    client, _ = client_override_db
    mock_dispatch.return_value = None
    resp = client.post(
        "/api/transcripts",
        json={"youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "transcript_job_id" in data
    assert data["status"] == "queued"
    mock_dispatch.assert_called_once()


@patch("app.api.routes_transcripts.dispatch_transcription_job")
def test_post_transcripts_persists_asr_engine(mock_dispatch, client_override_db):
    client, SessionFactory = client_override_db
    mock_dispatch.return_value = None
    resp = client.post(
        "/api/transcripts",
        json={
            "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "asr_engine": "sensevoice",
        },
    )
    assert resp.status_code == 200
    job_id = resp.json()["transcript_job_id"]
    session = SessionFactory()
    job = session.query(models.TranscriptionJob).filter_by(id=job_id).one()
    assert job.asr_engine == "sensevoice"
    session.close()


def test_post_transcripts_invalid_url(client_override_db):
    client, _ = client_override_db
    resp = client.post("/api/transcripts", json={"youtube_url": "not-a-url"})
    assert resp.status_code == 422


@patch("app.api.routes_transcripts.dispatch_transcription_job")
@patch(
    "app.api.routes_transcripts.probe_media_duration_seconds", return_value=10.0
)
@patch("app.api.routes_transcripts.get_settings")
def test_post_transcripts_upload_queues_job(
    mock_settings, mock_probe, mock_dispatch, client_override_db, tmp_path
):
    mock_settings.return_value = SimpleNamespace(
        audio_cache_dir=str(tmp_path),
        max_upload_bytes=50_000_000,
    )
    mock_dispatch.return_value = None
    client, SessionFactory = client_override_db
    files = {"file": ("clip.mp4", b"x" * 800, "video/mp4")}
    resp = client.post(
        "/api/transcripts/upload",
        data={"asr_engine": "whisperx"},
        files=files,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "transcript_job_id" in data
    assert mock_probe.called
    mock_dispatch.assert_called_once()
    session = SessionFactory()
    job = session.query(models.TranscriptionJob).filter_by(id=data["transcript_job_id"]).one()
    assert job.video.source_kind == "upload"
    session.close()


def test_post_transcripts_upload_rejects_non_mp4(client_override_db, tmp_path):
    with patch("app.api.routes_transcripts.get_settings") as m:
        m.return_value = SimpleNamespace(
            audio_cache_dir=str(tmp_path),
            max_upload_bytes=50_000_000,
        )
        client, _ = client_override_db
        files = {"file": ("clip.mov", b"x" * 100, "video/quicktime")}
        resp = client.post("/api/transcripts/upload", files=files)
        assert resp.status_code == 422


def test_get_status_unknown_job(client_override_db):
    client, _ = client_override_db
    resp = client.get("/api/transcripts/does-not-exist/status")
    assert resp.status_code == 404


def test_get_transcript_not_ready(client_override_db):
    client, SessionFactory = client_override_db
    session = SessionFactory()
    vid = models.Video(
        id="v1",
        video_id="dQw4w9WgXcQ",
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    )
    job = models.TranscriptionJob(
        id="j1",
        video_id="v1",
        status="running",
        stage="fetching_transcript",
        progress_pct=30,
    )
    session.add_all([vid, job])
    session.commit()
    session.close()

    resp = client.get("/api/transcripts/j1")
    assert resp.status_code == 409
