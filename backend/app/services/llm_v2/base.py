from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LlmCompletion:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LlmProvider(Protocol):
    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> LlmCompletion:
        """Run a single system+user completion."""
