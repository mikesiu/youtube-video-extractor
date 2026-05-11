class MissingApiKeyError(Exception):
    """OpenAI model selected without a request-scoped API key."""


class UnknownModelError(Exception):
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(f"Unknown model_id: {model_id!r}")


class OpenAiUpstreamError(Exception):
    """OpenAI-compatible HTTP API returned a non-success status."""

    def __init__(self, *, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def http_status_for_openai_upstream(openai_status: int) -> int:
    """Map upstream OpenAI HTTP codes to FastAPI responses (5xx -> 502)."""
    if openai_status >= 500:
        return 502
    if openai_status in (400, 401, 403, 404, 408, 409, 413, 415, 422, 429):
        return openai_status
    return 422
