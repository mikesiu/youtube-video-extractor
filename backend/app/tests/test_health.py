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
    assert data["asr"] == ["whisperx", "sensevoice"]
    assert data["llm"][0] == "qwen3-14b"
    assert "qwen2.5-7b-instruct" in data["llm"]
    assert "gemma4-26b" in data["llm"]
    assert "deepseek-r1-14b" in data["llm"]
    assert "openai/gpt-4o-mini" in data["llm"]
    assert len(data["llm"]) == 7

    llm_models = data["llm_models"]
    assert len(llm_models) == 7
    ollama_ids = [m["id"] for m in llm_models if not m["id"].startswith("openai/")]
    assert ollama_ids == [
        "qwen3-14b",
        "qwen2.5-7b-instruct",
        "gemma4-26b",
        "deepseek-r1-14b",
    ]
    qwen3 = next(m for m in llm_models if m["id"] == "qwen3-14b")
    assert qwen3["display_name"] == "Qwen3 14B"


def test_results_endpoint_removed(client):
    response = client.get("/api/results/example")
    assert response.status_code == 404
