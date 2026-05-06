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
    assert data["asr"] == []
    assert data["llm"] == []


def test_extract_endpoint_is_retired(client):
    response = client.post("/api/videos/extract", json={})
    assert response.status_code == 410


def test_jobs_endpoint_is_retired(client):
    response = client.get("/api/jobs/example")
    assert response.status_code == 410


def test_results_endpoint_removed(client):
    response = client.get("/api/results/example")
    assert response.status_code == 404
