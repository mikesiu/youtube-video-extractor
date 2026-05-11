from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_get_user_credentials_disabled_returns_503(client):
    with patch("app.api.routes_user_credentials.get_settings") as m:
        m.return_value = type(
            "S",
            (),
            {"user_credentials_filename": "", "audio_cache_dir": "./t"},
        )()
        r = client.get("/api/user-credentials")
    assert r.status_code == 503


def test_put_user_credentials_roundtrip(tmp_path, client):
    cred_file = "api_credentials.json"
    cache = tmp_path / "ac"
    cache.mkdir()
    with patch("app.api.routes_user_credentials.get_settings") as m:
        m.return_value = type(
            "S",
            (),
            {
                "user_credentials_filename": cred_file,
                "audio_cache_dir": str(cache),
            },
        )()
        body = {
            "version": 1,
            "profiles": [
                {
                    "id": "p1",
                    "name": "Test",
                    "providerType": "openai",
                    "apiKey": "sk-secret",
                    "baseUrl": None,
                }
            ],
            "defaultOpenAiProfileId": "p1",
        }
        w = client.put("/api/user-credentials", json=body)
        assert w.status_code == 200
        g = client.get("/api/user-credentials")
        assert g.status_code == 200
        data = g.json()
        assert data["profiles"][0]["id"] == "p1"
        assert data["profiles"][0]["apiKey"] == "sk-secret"
