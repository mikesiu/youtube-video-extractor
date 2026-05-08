class MissingApiKeyError(Exception):
    """OpenAI model selected without a request-scoped API key."""


class UnknownModelError(Exception):
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(f"Unknown model_id: {model_id!r}")
