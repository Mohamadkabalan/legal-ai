"""The real cross-encoders (opt-in: ``uv run pytest -m slow``; downloads 1.2 GB on first use)."""

from pathlib import Path

import pytest

from lex.core.models_config import load_models_config
from lex.retrieval.rerank import LocalReranker

pytestmark = pytest.mark.slow

REPO = Path(__file__).parents[3]
QUERY = "Can a customer make us delete their personal data?"
ERASURE = (
    "The data subject shall have the right to obtain from the controller the erasure of "
    "personal data concerning him or her without undue delay."
)
PROHIBITED = (
    "The placing on the market of an AI system that deploys subliminal techniques shall be "
    "prohibited."
)


@pytest.mark.parametrize("name", ["bge-reranker-base", "ms-marco-minilm-l-12-v2"])
def test_a_relevant_passage_scores_higher(name: str) -> None:
    spec = load_models_config(REPO / "config" / "models.yaml").reranker(name)
    reranker = LocalReranker(spec, REPO / ".cache" / "models")

    relevant, irrelevant = reranker.score([(QUERY, ERASURE), (QUERY, PROHIBITED)])
    # Pairs are scored sorted by length; the scores come back in the order given.
    long_relevant, short_irrelevant = reranker.score(
        [(QUERY, ERASURE + " " + ERASURE), (QUERY, "Prohibited.")]
    )

    assert 0.0 <= irrelevant < relevant <= 1.0
    assert short_irrelevant < long_relevant
    # A passage far longer than the model's input is truncated, not rejected.
    assert len(reranker.score([(QUERY, ERASURE * 200)])) == 1
