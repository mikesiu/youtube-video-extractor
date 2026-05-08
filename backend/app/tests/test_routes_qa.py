from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.qa.constants import QA_REFUSAL_SENTINEL
from app.services.qa.errors import TranscriptTooLongError
from app.services.qa.qa_service import QaOutcome


def test_qa_missing_api_key():
    with patch("app.api.routes_qa.ask_transcript") as mock_ask:
        from app.services.llm_v2.exceptions import MissingApiKeyError

        mock_ask.side_effect = MissingApiKeyError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/qa",
            json={
                "question": "What is this about?",
                "model_id": "openai/gpt-4o-mini",
            },
        )
        assert r.status_code == 400
        assert r.json()["detail"] == "missing_api_key"


def test_qa_transcript_not_found():
    with patch("app.api.routes_qa.ask_transcript") as mock_ask:
        from app.services.summarization.errors import TranscriptNotFoundError

        mock_ask.side_effect = TranscriptNotFoundError()
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/missing/qa",
            json={"question": "Hi?", "model_id": "qwen2.5-7b-instruct"},
        )
        assert r.status_code == 404


def test_qa_transcript_too_long_when_service_still_raises():
    """Last-resort budget failure (e.g. single segment larger than context)."""
    with patch("app.api.routes_qa.ask_transcript") as mock_ask:
        mock_ask.side_effect = TranscriptTooLongError(
            estimated_prompt_tokens=200_000,
            limit=120_000,
        )
        client = TestClient(app)
        r = client.post(
            "/api/transcripts/t1/qa",
            json={"question": "Hi?", "model_id": "qwen2.5-7b-instruct"},
        )
        assert r.status_code == 422
        body = r.json()["detail"]
        assert body["code"] == "transcript_too_long"
        assert body["estimated_prompt_tokens"] == 200_000
        assert body["limit"] == 120_000


@patch("app.api.routes_qa.ask_transcript")
def test_qa_success_refused(mock_ask):
    mock_ask.return_value = QaOutcome(
        answer=QA_REFUSAL_SENTINEL,
        model_id="qwen2.5-7b-instruct",
        token_usage={"input": 50, "output": 10},
        refused=True,
        retrieval_used=False,
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/qa",
        json={"question": "Unknown fact?", "model_id": "qwen2.5-7b-instruct"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == QA_REFUSAL_SENTINEL
    assert data["refused"] is True
    assert data["retrieval_used"] is False
    assert data["token_usage"] == {"input": 50, "output": 10}


@patch("app.api.routes_qa.ask_transcript")
def test_qa_success_with_answer(mock_ask):
    mock_ask.return_value = QaOutcome(
        answer="At [00:01:00] they discuss the topic.",
        model_id="llama3.1-8b-instruct",
        token_usage=None,
        refused=False,
        retrieval_used=False,
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/qa",
        json={"question": "What happens at one minute?", "model_id": "llama3.1-8b-instruct"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["refused"] is False
    assert data["retrieval_used"] is False
    assert data["token_usage"] is None


@patch("app.api.routes_qa.ask_transcript")
def test_qa_success_retrieval_used(mock_ask):
    mock_ask.return_value = QaOutcome(
        answer="Snippet-based answer.",
        model_id="qwen2.5-7b-instruct",
        token_usage={"input": 10, "output": 5},
        refused=False,
        retrieval_used=True,
    )
    client = TestClient(app)
    r = client.post(
        "/api/transcripts/t1/qa",
        json={"question": "Long video?", "model_id": "qwen2.5-7b-instruct"},
    )
    assert r.status_code == 200
    assert r.json()["retrieval_used"] is True
