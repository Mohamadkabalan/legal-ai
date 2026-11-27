"""``config/models.yaml``: which models Lex uses, pinned to exact versions, and their prices."""

from decimal import Decimal
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["rewrite", "generate", "judge", "dataset"]
"""What an LLM call is for. Each role has its own model settings, and the spend ledger
records it as the call's purpose."""

ROLES: tuple[Role, ...] = ("rewrite", "generate", "judge", "dataset")

Effort = Literal["low", "medium", "high", "xhigh", "max"]
"""Reasoning effort; both providers accept these values."""

ProviderName = Literal["anthropic", "openai"]


class PinnedModel(BaseModel):
    """A local ONNX model, pinned to one commit of its Hugging Face repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_file: str
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fastembed_model: str
    """The name fastembed knows the model by; it selects pooling and post-processing."""
    max_input_tokens: int
    """The model's input limit, including special tokens such as [CLS] and [SEP]."""


class EmbeddingModelSpec(PinnedModel):
    dimensions: int
    query_instruction: str = ""
    """Put before a search query (not before documents), as the model card recommends."""


class RerankerModelSpec(PinnedModel):
    """A cross-encoder: it scores a (query, passage) pair, truncated to ``max_input_tokens``."""


class ModelPrice(BaseModel):
    """USD per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)
    cache_read: Decimal = Field(ge=0)
    cache_write: Decimal = Field(ge=0)


class RoleConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    effort: Effort
    max_tokens: int = Field(gt=0)
    """The output limit, thinking included."""
    timeout_s: float = Field(gt=0)
    """The whole call, retries included."""
    first_token_timeout_s: float | None = Field(default=None, gt=0)
    """Streamed calls only: the longest wait for the first token of text."""


class ProviderConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fallbacks: tuple[str, ...] = ()
    """Models the provider retries on when the requested model declines (Anthropic only)."""
    roles: dict[Role, RoleConfig]

    @model_validator(mode="after")
    def _every_role_is_configured(self) -> Self:
        missing = [role for role in ROLES if role not in self.roles]
        if missing:
            raise ValueError(f"no settings for roles: {', '.join(missing)}")
        return self

    def models(self) -> set[str]:
        return {role.model for role in self.roles.values()} | set(self.fallbacks)


class LLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prices: dict[str, ModelPrice]
    anthropic: ProviderConfig
    openai: ProviderConfig

    @model_validator(mode="after")
    def _every_model_has_a_price(self) -> Self:
        unpriced = (self.anthropic.models() | self.openai.models()) - self.prices.keys()
        if unpriced:
            raise ValueError(f"no price for models: {', '.join(sorted(unpriced))}")
        if self.openai.fallbacks:
            raise ValueError("OpenAI has no server-side fallback; remove openai.fallbacks")
        return self

    def provider(self, name: ProviderName) -> ProviderConfig:
        return self.anthropic if name == "anthropic" else self.openai


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embeddings: dict[str, EmbeddingModelSpec]
    rerankers: dict[str, RerankerModelSpec]
    llm: LLMConfig

    def embedding(self, name: str) -> EmbeddingModelSpec:
        return _lookup(self.embeddings, name, "embedding model")

    def reranker(self, name: str) -> RerankerModelSpec:
        return _lookup(self.rerankers, name, "reranker")


def _lookup[T](models: dict[str, T], name: str, what: str) -> T:
    try:
        return models[name]
    except KeyError:
        known = ", ".join(sorted(models))
        raise KeyError(f"unknown {what} {name!r}; known: {known}") from None


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
