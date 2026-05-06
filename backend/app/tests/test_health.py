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
    assert data["asr"] == ["whisperx"]
    assert data["llm"][0] == "qwen2.5-7b-instruct"
    assert "openai/gpt-4o-mini" in data["llm"]
    assert len(data["llm"]) == 5


def test_results_endpoint_removed(client):
    response = client.get("/api/results/example")
    assert response.status_code == 404
