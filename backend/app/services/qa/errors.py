from __future__ import annotations


class TranscriptTooLongError(Exception):
    """Estimated prompt tokens exceed the model context budget."""

    def __init__(self, *, estimated_prompt_tokens: int, limit: int):
        self.estimated_prompt_tokens = estimated_prompt_tokens
        self.limit = limit
        super().__init__(
            f"transcript_too_long: ~{estimated_prompt_tokens} prompt tokens "
            f"exceed budget (~{limit} available for input)"
        )
