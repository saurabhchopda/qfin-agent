"""Bounded language-model access. Providers return text; callers validate it."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from typing import Protocol

import structlog
from pydantic import BaseModel, SecretStr

logger = structlog.get_logger(__name__)


class ChatProvider(Protocol):
    """Anything that turns two strings into one. No tools are ever attached."""

    model: str

    async def complete(self, system: str, user: str) -> str: ...


class ProviderFailure(StrEnum):
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"


class ProviderCall(BaseModel):
    """Outcome of a bounded call. `error_type` is an exception class name, never its message."""

    model: str
    attempts: int
    text: str | None = None
    failure: ProviderFailure | None = None
    error_type: str | None = None


async def call_bounded(
    provider: ChatProvider, system: str, user: str, *, timeout_s: float = 20.0, max_attempts: int = 2
) -> ProviderCall:
    """Call a provider with a per-attempt timeout and a hard attempt limit.

    Exception messages can echo prompts or credentials, so only the class name is kept.
    """
    failure, error_type = ProviderFailure.UNAVAILABLE, None
    for attempt in range(1, max_attempts + 1):
        try:
            text = await asyncio.wait_for(provider.complete(system, user), timeout_s)
            return ProviderCall(model=provider.model, attempts=attempt, text=text)
        except TimeoutError:
            failure, error_type = ProviderFailure.TIMEOUT, "TimeoutError"
        except Exception as exc:  # Provider SDKs raise many unrelated types.
            failure, error_type = ProviderFailure.UNAVAILABLE, type(exc).__name__
        logger.warning("provider_attempt_failed", model=provider.model, attempt=attempt, error_type=error_type)
    return ProviderCall(model=provider.model, attempts=max_attempts, failure=failure, error_type=error_type)


class OpenAIProvider:
    """Live provider. Imported lazily so offline commands never load the SDK."""

    def __init__(self, model: str, api_key: SecretStr):
        from langchain_openai import ChatOpenAI

        self.model = model
        self._client = ChatOpenAI(model=model, api_key=api_key, temperature=0, max_retries=0)

    async def complete(self, system: str, user: str) -> str:
        text, _, _ = await self.complete_measured(system, user)
        return text

    async def complete_measured(self, system: str, user: str) -> tuple[str, int | None, int | None]:
        """Return usage with this response so concurrent calls never share mutable metadata."""
        response = await self._client.ainvoke([("system", system), ("human", user)])
        usage = response.usage_metadata
        text = response.content if isinstance(response.content, str) else str(response.content)
        return text, usage["input_tokens"] if usage else None, usage["output_tokens"] if usage else None
