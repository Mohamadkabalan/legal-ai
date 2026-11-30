"""Build the configured provider with its SDK client."""

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import SecretStr

from lex.core.models_config import LLMConfig
from lex.core.settings import LLMSettings
from lex.llm.anthropic_provider import AnthropicProvider
from lex.llm.base import LLMProvider
from lex.llm.openai_provider import OpenAIProvider


class MissingAPIKeyError(ValueError):
    pass


def build_provider(
    settings: LLMSettings, config: LLMConfig, *, trace_content: bool = False
) -> LLMProvider:
    """The configured provider. ``trace_content`` lets the Anthropic SDK's own spans carry
    prompts and answers; by default they carry metadata only."""
    retries = settings.llm_max_retries
    if settings.llm_provider == "anthropic":
        key = _require(settings.anthropic_api_key, "ANTHROPIC_API_KEY")
        client = AsyncAnthropic(
            api_key=key,
            max_retries=retries,
            open_telemetry={
                "traces": {"content_mode": "content" if trace_content else "metadata_only"}
            },
        )
        return AnthropicProvider(client, config.anthropic, config.prices)
    key = _require(settings.openai_api_key, "OPENAI_API_KEY")
    return OpenAIProvider(
        AsyncOpenAI(api_key=key, max_retries=retries), config.openai, config.prices
    )


def _require(key: SecretStr | None, variable: str) -> str:
    if key is None or not key.get_secret_value():
        raise MissingAPIKeyError(f"{variable} is not set; see .env.example")
    return key.get_secret_value()
