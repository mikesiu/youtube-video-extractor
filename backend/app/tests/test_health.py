import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_models(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "faster_whisper" in data["asr"]
    assert "qwen2.5-7b-instruct" in data["llm"]


def test_extract_creates_job(client):
    response = client.post(
        "/api/videos/extract",
        json={
            "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "prompt": "What advice is given about dancing?",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "pending"


def test_get_job_status(client):
    create = client.post(
        "/api/videos/extract",
        json={
            "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "prompt": "What advice is given about dancing?",
        },
    )
    job_id = create.json()["job_id"]

    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json()["job_id"] == job_id
    assert response.json()["status"] == "pending"


def test_get_job_not_found(client):
    response = client.get("/api/jobs/nonexistent-id")
    assert response.status_code == 404


def test_get_result_not_available(client):
    create = client.post(
        "/api/videos/extract",
        json={
            "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "prompt": "What advice is given about dancing?",
        },
    )
    job_id = create.json()["job_id"]

    response = client.get(f"/api/results/{job_id}")
    assert response.status_code == 404
