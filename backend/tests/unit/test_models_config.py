from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from lex.core.models_config import ROLES, ModelsConfig, load_models_config
from tests.unit.llm.mock_http import MODELS_CONFIG


def test_committed_config_covers_every_role_for_both_providers() -> None:
    llm = load_models_config(MODELS_CONFIG).llm

    for provider in (llm.anthropic, llm.openai):
        assert set(provider.roles) == set(ROLES)
    assert llm.anthropic.roles["generate"].model == "claude-opus-5-5"
    assert llm.anthropic.fallbacks == ("claude-opus-5",)
    assert llm.provider("openai").roles["generate"].model == "gpt-6.2-sol"


def committed() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(MODELS_CONFIG.read_text("utf-8"))
    return raw


def test_every_model_needs_a_price() -> None:
    raw = committed()
    del raw["llm"]["prices"]["claude-opus-5"]

    with pytest.raises(ValidationError, match="no price for models: claude-opus-5"):
        ModelsConfig.model_validate(raw)


def test_every_role_needs_settings() -> None:
    raw = committed()
    del raw["llm"]["openai"]["roles"]["judge"]

    with pytest.raises(ValidationError, match="no settings for roles: judge"):
        ModelsConfig.model_validate(raw)


def test_openai_takes_no_fallbacks() -> None:
    raw = committed()
    raw["llm"]["openai"]["fallbacks"] = ["gpt-6.2-sol"]

    with pytest.raises(ValidationError, match="OpenAI has no server-side fallback"):
        ModelsConfig.model_validate(raw)


def test_committed_rerankers() -> None:
    config = load_models_config(MODELS_CONFIG)

    assert config.reranker("bge-reranker-base").fastembed_model == "BAAI/bge-reranker-base"
    assert config.reranker("ms-marco-minilm-l-12-v2").max_input_tokens == 512
    assert config.embedding("bge-base-en-v1.5").query_instruction.startswith("Represent")
    with pytest.raises(KeyError, match="unknown reranker 'x'; known: bge-reranker-base"):
        config.reranker("x")
