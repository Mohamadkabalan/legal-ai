"""``config/models.yaml``: which models Lex uses, pinned to exact versions."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class EmbeddingModelSpec(BaseModel):
    """A local ONNX embedding model, pinned to one commit of its Hugging Face repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_file: str
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fastembed_model: str
    """The name fastembed knows the model by; it selects pooling and normalisation."""
    dimensions: int
    max_input_tokens: int
    """The model's input limit, including special tokens such as [CLS] and [SEP]."""


class ModelsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embeddings: dict[str, EmbeddingModelSpec]

    def embedding(self, name: str) -> EmbeddingModelSpec:
        try:
            return self.embeddings[name]
        except KeyError:
            known = ", ".join(sorted(self.embeddings))
            raise KeyError(f"unknown embedding model {name!r}; known: {known}") from None


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
