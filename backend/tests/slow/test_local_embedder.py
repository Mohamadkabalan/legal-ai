"""The real ONNX model (opt-in: ``uv run pytest -m slow``; downloads 218 MB on first use)."""

import math
from pathlib import Path

import pytest

from lex.core.models_config import load_models_config
from lex.embeddings.local import LocalEmbedder
from lex.ingest.chunking.structural import StructuralChunker
from lex.ingest.snapshots import load_snapshot
from lex.ingest.sources import load_sources, parse_source

pytestmark = pytest.mark.slow

REPO = Path(__file__).parents[3]


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    spec = load_models_config(REPO / "config" / "models.yaml").embedding("bge-base-en-v1.5")
    return LocalEmbedder(spec, REPO / ".cache" / "models")


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_embeddings_are_normalised_and_meaningful(embedder: LocalEmbedder) -> None:
    query, erasure, prohibited = embedder.embed_documents(
        [
            "Can a customer make us delete their personal data?",
            "The data subject shall have the right to obtain from the controller the erasure "
            "of personal data concerning him or her without undue delay.",
            "The placing on the market of an AI system that deploys subliminal techniques "
            "shall be prohibited.",
        ]
    )

    assert len(query) == 768
    assert math.isclose(cosine(query, query), 1.0, rel_tol=1e-4)
    assert cosine(query, erasure) > cosine(query, prohibited)
    assert embedder.tokenizer.capacity == 510


def test_queries_get_the_instruction_and_still_find_their_passage(
    embedder: LocalEmbedder,
) -> None:
    question = "Can a customer make us delete their personal data?"
    [query] = embedder.embed_queries([question])
    [as_document] = embedder.embed_documents([question])
    erasure, prohibited = embedder.embed_documents(
        [
            "The data subject shall have the right to obtain from the controller the erasure "
            "of personal data concerning him or her without undue delay.",
            "The placing on the market of an AI system that deploys subliminal techniques "
            "shall be prohibited.",
        ]
    )

    assert cosine(query, as_document) < 0.999  # the instruction changes the embedding
    assert cosine(query, erasure) > cosine(query, prohibited)


def test_structural_chunks_of_the_corpus_fit_the_budget(embedder: LocalEmbedder) -> None:
    chunker = StructuralChunker(embedder.tokenizer)
    for source in load_sources(REPO / "data" / "sources.yaml"):
        doc = parse_source(source, load_snapshot(REPO / "data" / "snapshots", source.slug))
        assert max(chunk.token_count for chunk in chunker.chunk(doc)) <= 400, source.slug
