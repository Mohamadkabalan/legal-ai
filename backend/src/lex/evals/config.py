"""Eval configs (``evals/configs/*.yaml``): the pipeline settings one eval run uses.

A config names itself and overrides fields of ``RetrievalConfig``; experiments are configs
that differ from ``default.yaml`` in one factor (PLAN.md, section 8.9).
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from lex.retrieval.config import RetrievalConfig


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    description: str = ""
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker_model: str | None = None
    """A key under ``rerankers`` in the models config; ``None`` uses LEX_RERANKER_MODEL."""


def load_eval_config(path: Path) -> EvalConfig:
    return EvalConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
