import pytest

from lex.retrieval.glossary import Glossary

GLOSSARY = Glossary.load(
    """
entries:
  - {terms: [DPIA], expansion: data protection impact assessment}
  - {terms: [SA, DPA], expansion: supervisory authority}
  - {terms: [DPA], expansion: processor contract}
  - {terms: [right to be forgotten, delete], expansion: erasure}
"""
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("When is a DPIA required?", ["data protection impact assessment"]),
        ("Do we need DPIAs for this?", ["data protection impact assessment"]),
        # Acronyms match only in capitals, and only as whole words.
        ("dpia", []),
        ("Is the SAAS model in scope?", []),
        ("Which SA is competent?", ["supervisory authority"]),
        # A term in two entries gets both expansions, each once.
        ("Our DPA says the DPA must sign", ["supervisory authority", "processor contract"]),
        # Other terms match in any case, across hyphens, with a plural s.
        ("The Right-to-be-Forgotten", ["erasure"]),
        ("Can they delete it? Who deletes it?", ["erasure"]),
        ("undeleted", []),
    ],
)
def test_expansions(text: str, expected: list[str]) -> None:
    assert GLOSSARY.expansions(text) == expected


def test_american_spellings_get_their_british_forms() -> None:
    assert GLOSSARY.expansions("data minimization, organizations, analyzed, realize") == [
        "minimisation",
        "organisations",
        "analysed",
        "realise",
    ]
    assert GLOSSARY.expansions("the size of the prize, citizens") == []


def test_the_committed_glossary_loads() -> None:
    glossary = Glossary.load()

    assert glossary.expansions("When is a DPIA needed for a chatbot?") == [
        "data protection impact assessment",
        "AI system intended to interact directly with natural persons",
    ]
