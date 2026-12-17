from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


def test_knowledge_missing_api_key():
    with patch(
        "app.api.routes_knowledge.generate_knowledge_document",
    ) as mock_fn:
        from app.services.llm_v2.exceptions import MissingApiKeyError

        mock_fn.side_effect = MissingApiKeyError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/knowledge",
            json={"model_id": "openai/gpt-4o-mini"},
        )
        assert r.status_code == 400
        assert r.json()["detail"] == "missing_api_key"


def test_knowledge_transcript_not_found():
    with patch(
        "app.api.routes_knowledge.generate_knowledge_document",
    ) as mock_fn:
        from app.services.summarization.errors import TranscriptNotFoundError

        mock_fn.side_effect = TranscriptNotFoundError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/missing/knowledge",
            json={"model_id": "qwen2.5-7b-instruct"},
        )
        assert r.status_code == 404


def test_knowledge_openai_upstream_429():
    with patch(
        "app.api.routes_knowledge.generate_knowledge_document",
    ) as mock_fn:
        from app.services.llm_v2.exceptions import OpenAiUpstreamError

        mock_fn.side_effect = OpenAiUpstreamError(
            status_code=429,
            message="Rate limit exceeded",
        )
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/knowledge",
            json={"model_id": "openai/gpt-4o-mini", "openai_api_key": "sk-x"},
        )
    assert r.status_code == 429
    body = r.json()["detail"]
    assert body["code"] == "openai_upstream_error"
    assert body["openai_status"] == 429


@patch("app.api.routes_knowledge.generate_knowledge_document")
def test_knowledge_unknown_model(mock_fn):
    from app.services.llm_v2.exceptions import UnknownModelError

    mock_fn.side_effect = UnknownModelError("unknown-model")
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/knowledge",
        json={"model_id": "unknown-model"},
    )
    assert r.status_code == 422
    assert "Unknown model_id" in r.json()["detail"]


@patch("app.api.routes_knowledge.generate_knowledge_document")
def test_knowledge_success(mock_fn):
    from app.services.knowledge.knowledge_service import KnowledgeOutcome

    mock_fn.return_value = KnowledgeOutcome(
        knowledge_id="kid",
        content="# Knowledge\n\n## Overview\nHello",
        model_id="qwen2.5-7b-instruct",
        cached=False,
        is_truncated=True,
        language="en",
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/knowledge",
        json={"model_id": "qwen2.5-7b-instruct"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["knowledge_id"] == "kid"
    assert data["content"].startswith("# Knowledge")
    assert data["cached"] is False
    assert data["is_truncated"] is True
    assert data["language"] == "en"
    mock_fn.assert_called_once()
    assert mock_fn.call_args.kwargs["language"] == "en"


@patch("app.api.routes_knowledge.generate_knowledge_document")
def test_knowledge_passes_zh_hant_language(mock_fn):
    from app.services.knowledge.knowledge_service import KnowledgeOutcome

    mock_fn.return_value = KnowledgeOutcome(
        knowledge_id="kid-zh",
        content="# 知識文件",
        model_id="qwen2.5-7b-instruct",
        cached=False,
        is_truncated=False,
        language="zh-Hant",
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/knowledge",
        json={"model_id": "qwen2.5-7b-instruct", "language": "zh-Hant"},
    )
    assert r.status_code == 200
    assert r.json()["language"] == "zh-Hant"
    assert mock_fn.call_args.kwargs["language"] == "zh-Hant"


def test_knowledge_rejects_unsupported_language():
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/knowledge",
        json={"model_id": "qwen2.5-7b-instruct", "language": "zh-Hans"},
    )
    assert r.status_code == 422
