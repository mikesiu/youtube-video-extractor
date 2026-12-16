from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


def test_summarize_missing_api_key():
    with patch(
        "app.api.routes_summarize.summarize_transcript",
    ) as mock_sum:
        from app.services.llm_v2.exceptions import MissingApiKeyError

        mock_sum.side_effect = MissingApiKeyError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/summarize",
            json={"model_id": "openai/gpt-4o-mini"},
        )
        assert r.status_code == 400
        assert r.json()["detail"] == "missing_api_key"


def test_summarize_transcript_not_found():
    with patch(
        "app.api.routes_summarize.summarize_transcript",
    ) as mock_sum:
        from app.services.summarization.errors import TranscriptNotFoundError

        mock_sum.side_effect = TranscriptNotFoundError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/missing/summarize",
            json={"model_id": "qwen2.5-7b-instruct"},
        )
        assert r.status_code == 404


def test_summarize_openai_upstream_429():
    with patch(
        "app.api.routes_summarize.summarize_transcript",
    ) as mock_sum:
        from app.services.llm_v2.exceptions import OpenAiUpstreamError

        mock_sum.side_effect = OpenAiUpstreamError(
            status_code=429,
            message="Rate limit exceeded",
        )
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/summarize",
            json={"model_id": "openai/gpt-4o-mini", "openai_api_key": "sk-x"},
        )
    assert r.status_code == 429
    body = r.json()["detail"]
    assert body["code"] == "openai_upstream_error"
    assert body["openai_status"] == 429
    assert "Rate limit" in body["message"]


def test_summarize_openai_upstream_503_maps_to_502():
    with patch(
        "app.api.routes_summarize.summarize_transcript",
    ) as mock_sum:
        from app.services.llm_v2.exceptions import OpenAiUpstreamError

        mock_sum.side_effect = OpenAiUpstreamError(
            status_code=503,
            message="Service unavailable",
        )
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/summarize",
            json={"model_id": "openai/gpt-4o-mini", "openai_api_key": "sk-x"},
        )
    assert r.status_code == 502


@patch("app.api.routes_summarize.summarize_transcript")
def test_summarize_unknown_model(mock_sum):
    from app.services.llm_v2.exceptions import UnknownModelError

    mock_sum.side_effect = UnknownModelError("unknown-model")
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/summarize",
        json={"model_id": "unknown-model"},
    )
    assert r.status_code == 422
    assert "Unknown model_id" in r.json()["detail"]


@patch("app.api.routes_summarize.summarize_transcript")
def test_summarize_accepts_qwen3_14b(mock_sum):
    from app.services.summarization.summarize_service import SummarizeOutcome

    mock_sum.return_value = SummarizeOutcome(
        summary_id="sid-qwen3",
        content="Summary from Qwen3.",
        model_id="qwen3-14b",
        cached=False,
        is_truncated=False,
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/summarize",
        json={"model_id": "qwen3-14b"},
    )
    assert r.status_code == 200
    assert r.json()["model_id"] == "qwen3-14b"


@patch("app.api.routes_summarize.summarize_transcript")
def test_summarize_success(mock_sum):
    from app.services.summarization.summarize_service import SummarizeOutcome

    mock_sum.return_value = SummarizeOutcome(
        summary_id="sid",
        content="# Hi",
        model_id="qwen2.5-7b-instruct",
        cached=False,
        is_truncated=True,
        language="en",
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/summarize",
        json={"model_id": "qwen2.5-7b-instruct"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary_id"] == "sid"
    assert data["content"] == "# Hi"
    assert data["cached"] is False
    assert data["is_truncated"] is True
    assert data["language"] == "en"
    mock_sum.assert_called_once()
    assert mock_sum.call_args.kwargs["language"] == "en"


@patch("app.api.routes_summarize.summarize_transcript")
def test_summarize_passes_zh_hant_language(mock_sum):
    from app.services.summarization.summarize_service import SummarizeOutcome

    mock_sum.return_value = SummarizeOutcome(
        summary_id="sid-zh",
        content="摘要",
        model_id="qwen2.5-7b-instruct",
        cached=False,
        is_truncated=False,
        language="zh-Hant",
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/summarize",
        json={"model_id": "qwen2.5-7b-instruct", "language": "zh-Hant"},
    )
    assert r.status_code == 200
    assert r.json()["language"] == "zh-Hant"
    assert mock_sum.call_args.kwargs["language"] == "zh-Hant"


def test_summarize_rejects_unsupported_language():
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/summarize",
        json={"model_id": "qwen2.5-7b-instruct", "language": "zh-Hans"},
    )
    assert r.status_code == 422


def test_get_summary_not_found():
    client = TestClient(app)
    r = client.get("/api/summaries/nonexistent-id")
    assert r.status_code == 404
