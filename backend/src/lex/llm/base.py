"""The provider interface: two operations, implemented once per provider and by a fake.

Providers translate requests and errors; they do not enforce deadlines, meter spend or
cache. ``LLMClient`` does that, the same way for every provider.
"""

from collections.abc import AsyncGenerator, Mapping
from typing import Protocol

from pydantic import BaseModel

from lex.core.models_config import ModelPrice, ProviderConfig
from lex.llm.types import LLMRequest, StreamEvent, Structured


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def config(self) -> ProviderConfig:
        """The model settings per role, and the fallback models."""
        ...

    @property
    def prices(self) -> Mapping[str, ModelPrice]: ...

    async def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Structured[T]:
        """One call whose answer is an instance of ``schema``."""
        ...

    def stream(self, request: LLMRequest) -> AsyncGenerator[StreamEvent]:
        """Text deltas as they arrive, then ``Done`` with the whole completion."""
        ...

    async def aclose(self) -> None:
        """Close the provider's HTTP connections."""
        ...
