from pathlib import Path

import pytest

from lex.evals.corpus import Corpus, load_corpus


@pytest.fixture(scope="session")
def corpus(data_dir: Path) -> Corpus:
    """The real frozen corpus, parsed once per session (about 12 s)."""
    return load_corpus(data_dir)
