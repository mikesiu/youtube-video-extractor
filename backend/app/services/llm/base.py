"""Abstract base for LLM providers.

All concrete providers (e.g. OllamaClient) must implement LLMProvider.chat().
The rest of the LLM layer depends only on this interface, keeping providers
swappable without touching business logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class LLMProviderError(Exception):
    """Raised for provider-level failures: unknown model key, HTTP errors,
    connection failures, etc.  Never raised for JSON parse failures — those
    are surfaced via LLMResponse.parsed being None.
    """


@dataclass
class LLMMessage:
    """A single message in a chat exchange."""

    role: str     # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    """The result of a single LLM chat call."""

    content: str          # raw text from the model
    parsed: Any           # parsed JSON object, or None if unavailable / parse failed
    model: str            # ollama model name that produced this response


class LLMProvider(ABC):
    """Abstract interface for all LLM backends."""

    @abstractmethod
    def chat(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a chat request and return the model's response.

        Args:
            messages: Conversation history in chronological order.
            json_mode: If True, instructs the provider to request structured
                JSON output and attempt to parse the response.  On parse
                failure, LLMResponse.parsed is None — callers must handle this.

        Returns:
            LLMResponse with content, parsed result, and model name.

        Raises:
            LLMProviderError: For transport or provider-level failures.
        """
