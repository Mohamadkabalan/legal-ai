"""Requests to and results from an LLM, independent of the provider."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from lex.core.models_config import Role


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    """Selects the model settings (config/models.yaml) and is the purpose in the spend ledger."""
    system: str
    messages: tuple[Message, ...]
    prompt_version: str
    """Names the prompt template. It is part of the cache key: change it with the prompt."""


class Usage(BaseModel):
    """Tokens as billed. ``input_tokens`` excludes cache reads and writes, which are priced
    separately; ``output_tokens`` includes thinking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class Attempt(BaseModel):
    """One model's run. A request a fallback model served has one per model that ran."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    usage: Usage


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    model: str
    """The model that produced the text: a fallback model if the requested one declined."""
    attempts: tuple[Attempt, ...]
    cost_usd: Decimal
    """What the call cost, or would have cost when served from the cache."""
    latency_ms: int
    request_id: str | None
    """The provider's id for the call, for support tickets: Anthropic's request id or
    OpenAI's response id."""
    cached: bool = False

    @property
    def usage(self) -> Usage:
        return sum((attempt.usage for attempt in self.attempts), Usage())


@dataclass(frozen=True)
class Structured[T: BaseModel]:
    output: T
    completion: Completion


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Done:
    completion: Completion


type StreamEvent = TextDelta | Done
