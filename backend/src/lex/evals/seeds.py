"""Which source units the dataset generator is shown, per category (PLAN.md, section 8.2).

Seeds are sampled with a seeded RNG, so a generation run is reproducible (and, with the LLM
cache, free to repeat). Sampling is stratified:

- articles alternate between the AI Act and the GDPR and go round their chapters (annexes
  count as one more AI Act chapter); single-article, ambiguous and follow-up items draw
  from that one stream without repeating a unit;
- multi-article items come from the curated pairs first (``multi-article-pairs.yaml``),
  then from cross-references found in the articles' text;
- recitals and guidance paragraphs are spread over their documents in proportion to size,
  and over positions (recitals) or sections (guidance) within a document.

A seed unit longer than ``MAX_SEED_CHARS`` is replaced by one of its paragraphs, so the
generator always sees a whole unit.
"""

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from lex.evals.corpus import Corpus, article_level
from lex.evals.dataset import (
    INJECTION_ITEMS,
    QUOTAS,
    Category,
    UnanswerableKind,
    largest_remainder,
)
from lex.ingest.document import ParsedDocument, Unit
from lex.retrieval.refs import find_mentions

MAX_SEED_CHARS = 8000
MIN_SEED_CHARS = 300

REGULATIONS = ("ai-act", "gdpr")
"""The documents with articles, alternated in the article stream."""

_SKIPPED_HEADINGS = (
    "amendment",
    "entry into force",
    "repeal",
    "committee procedure",
    "exercise of the delegation",
    "review",
    "evaluation and review",
    "commission reports",
)
"""Articles that amend other acts, run the legislative machinery or schedule reviews of the
act: few compliance questions are about them."""

_SEED_KINDS = ("paragraph", "subparagraph", "point", "annex_part")

UNANSWERABLE_KINDS: tuple[UnanswerableKind, ...] = (
    "false_premise",
    "other_jurisdiction",
    "unrelated_law",
    "out_of_scope",
    "prompt_injection",
)


@dataclass(frozen=True)
class Seed:
    category: Category
    refs: tuple[str, ...]
    """The units shown to the generator; empty for unanswerable batches."""
    unanswerable_kind: UnanswerableKind | None = None
    count: int = 1
    """Items asked for in one call: more than one only for unanswerable batches."""


class CuratedPair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    refs: tuple[str, str]
    topic: str


class _PairsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pairs: list[CuratedPair]


def load_pairs(path: Path) -> list[CuratedPair]:
    return _PairsFile.model_validate(yaml.safe_load(path.read_text("utf-8"))).pairs


def candidate_counts(oversample: float) -> dict[Category, int]:
    """Candidates to generate per category, so that about ``oversample`` times the quota
    survive to selection (rejections and near-duplicates are dropped)."""
    return {category: math.ceil(quota * oversample) for category, quota in QUOTAS.items()}


def unanswerable_counts(oversample: float) -> dict[UnanswerableKind, int]:
    """Prompt-injection items are generated for their own quota; the rest of the
    unanswerable quota is shared evenly by the other kinds."""
    others = UNANSWERABLE_KINDS[:-1]
    per_kind = math.ceil((QUOTAS["unanswerable"] - INJECTION_ITEMS) * oversample / len(others))
    counts: dict[UnanswerableKind, int] = dict.fromkeys(others, per_kind)
    counts["prompt_injection"] = math.ceil(INJECTION_ITEMS * oversample)
    return counts


def plan_seeds(
    corpus: Corpus, pairs: list[CuratedPair], *, oversample: float, seed: int
) -> list[Seed]:
    """Every seed of a generation run, category by category, in selection order."""
    counts = candidate_counts(oversample)
    used: set[str] = set()
    articles = _ArticleStream(corpus, random.Random(f"{seed}:articles"), used)
    seeds = [Seed("single_article", (ref,)) for ref in articles.take(counts["single_article"])]
    seeds += [Seed("ambiguous", (ref,)) for ref in articles.take(counts["ambiguous"])]
    seeds += [
        Seed("follow_up", (ref,)) for ref in articles.take(counts["follow_up"], min_children=2)
    ]
    seeds += _multi_article(
        corpus, pairs, counts["multi_article"], random.Random(f"{seed}:multi"), used
    )
    seeds += _recitals(corpus, counts["recital"], random.Random(f"{seed}:recitals"))
    seeds += _guidance(corpus, counts["guidance"], random.Random(f"{seed}:guidance"))
    seeds += [
        Seed("unanswerable", (), kind, n) for kind, n in unanswerable_counts(oversample).items()
    ]
    return seeds


def seed_unit(doc: ParsedDocument, unit: Unit, rng: random.Random) -> Unit | None:
    """``unit`` itself when it is short enough, else one of its paragraphs (or points)."""
    if len(unit.text) <= MAX_SEED_CHARS:
        return unit
    parts = [
        u
        for u in doc.subtree(unit.ref)
        if u.kind in _SEED_KINDS and MIN_SEED_CHARS <= len(u.text) <= MAX_SEED_CHARS
    ]
    if not parts:
        return None
    shallowest = min(u.ref.count("/") for u in parts)
    return rng.choice([u for u in parts if u.ref.count("/") == shallowest])


class _ArticleStream:
    """Articles (and AI Act annexes) of both regulations: alternating, round the chapters."""

    def __init__(self, corpus: Corpus, rng: random.Random, used: set[str]) -> None:
        self._corpus = corpus
        self._rng = rng
        self._used = used
        self._streams = [self._chapters(corpus.documents[slug]) for slug in REGULATIONS]
        self._turn = 0

    def take(self, n: int, *, min_children: int = 0) -> list[str]:
        refs: list[str] = []
        exhausted = 0
        while len(refs) < n and exhausted < len(self._streams):
            stream = self._streams[self._turn % len(self._streams)]
            self._turn += 1
            unit = next(stream, None)
            if unit is None:
                exhausted += 1
                continue
            exhausted = 0
            doc = self._corpus.document_of(unit.ref)
            chosen = seed_unit(doc, unit, self._rng)
            if chosen is None or chosen.ref in self._used:
                continue
            children = [u for u in doc.units if u.parent_ref == chosen.ref]
            if len(children) < min_children:
                continue
            self._used.add(chosen.ref)
            refs.append(chosen.ref)
        return refs

    def _chapters(self, doc: ParsedDocument) -> Iterator[Unit]:
        groups: dict[str, list[Unit]] = {}
        chapter_of: dict[str, str] = {}
        for unit in doc.units:
            if unit.kind == "chapter":
                chapter_of[unit.ref] = unit.ref
            elif unit.parent_ref in chapter_of:
                chapter_of[unit.ref] = chapter_of[unit.parent_ref]
            eligible = unit.kind in ("article", "annex") and _substantive(unit)
            if eligible:
                groups.setdefault(chapter_of.get(unit.ref, "annexes"), []).append(unit)
        order = sorted(groups)
        self._rng.shuffle(order)
        for units in groups.values():
            self._rng.shuffle(units)
        while any(groups.values()):
            for chapter in order:
                if groups[chapter]:
                    yield groups[chapter].pop()


def _substantive(unit: Unit) -> bool:
    heading = (unit.heading or "").lower()
    body = unit.char_end - unit.body_start
    return body >= MIN_SEED_CHARS and not heading.startswith(_SKIPPED_HEADINGS)


def _multi_article(
    corpus: Corpus, pairs: list[CuratedPair], n: int, rng: random.Random, used: set[str]
) -> list[Seed]:
    seeds = [Seed("multi_article", pair.refs) for pair in pairs[:n]]
    seen = {frozenset(article_level(ref) for ref in pair.refs) for pair in pairs}
    labels = {unit.citation_label: unit for unit in corpus.units.values()}
    stream = _ArticleStream(corpus, rng, set())
    for ref in stream.take(len(corpus.units)):
        if len(seeds) >= n:
            break
        found = _cross_reference(corpus, corpus.unit(ref), labels, rng)
        if found is None:
            continue
        key = frozenset(article_level(r) for r in found)
        if key in seen or used & set(found):
            continue
        seen.add(key)
        seeds.append(Seed("multi_article", found))
    return seeds


def _cross_reference(
    corpus: Corpus, unit: Unit, labels: dict[str, Unit], rng: random.Random
) -> tuple[str, str] | None:
    """The first article that ``unit`` refers to in its text, as a pair of seed refs."""
    slug = unit.ref.split("/", 1)[0]
    own_article = article_level(unit.ref)
    for mention in find_mentions(unit.text):
        targets = [
            next((labels[label] for label in chain if label in labels), None)
            for chain in mention.chains
        ]
        resolved = [t for t in targets if t is not None]
        if len(resolved) > 1:  # no regulation named: read it as this regulation's own
            resolved = [t for t in resolved if t.ref.startswith(f"{slug}/")]
        if len(resolved) != 1:
            continue
        target = resolved[0]
        if article_level(target.ref) == own_article:
            continue
        if not target.ref.split("/")[1].startswith(("art-", "annex-")):
            continue  # a chapter or section: too broad to be one source
        chosen = seed_unit(corpus.document_of(target.ref), target, rng)
        if chosen is not None:
            return unit.ref, chosen.ref
    return None


def _recitals(corpus: Corpus, n: int, rng: random.Random) -> list[Seed]:
    docs = [
        doc for slug, doc in corpus.documents.items() if corpus.sources[slug].kind == "recitals"
    ]
    shares = largest_remainder(n, {doc.slug: float(len(doc.units)) for doc in docs})
    per_doc: list[list[str]] = []
    for doc in docs:
        eligible = [u for u in doc.units if u.kind == "recital" and len(u.text) >= MIN_SEED_CHARS]
        k = min(shares[doc.slug], len(eligible))
        if k == 0:
            continue
        # One recital from each of k equal stretches of the preamble.
        bins = [eligible[i * len(eligible) // k : (i + 1) * len(eligible) // k] for i in range(k)]
        per_doc.append([rng.choice(stretch).ref for stretch in bins if stretch])
    return [Seed("recital", (ref,)) for ref in _interleave(per_doc)]


def _guidance(corpus: Corpus, n: int, rng: random.Random) -> list[Seed]:
    docs = [
        doc for slug, doc in corpus.documents.items() if corpus.sources[slug].kind == "guidance"
    ]
    paragraphs = {
        doc.slug: [u for u in doc.units if u.kind == "guidance_paragraph"] for doc in docs
    }
    shares = largest_remainder(n, {slug: float(len(p)) for slug, p in paragraphs.items()})
    per_doc: list[list[tuple[str, ...]]] = []
    for slug, units in paragraphs.items():
        sections: dict[str | None, list[Unit]] = {}
        for unit in units:
            sections.setdefault(unit.parent_ref, []).append(unit)
        order = list(sections)
        rng.shuffle(order)
        picked: list[tuple[str, ...]] = []
        for section in (order * shares[slug])[: shares[slug]]:
            members = sections[section]
            start = rng.randrange(len(members))
            window: list[Unit] = []
            for unit in members[start : start + 3]:
                if sum(len(u.text) for u in [*window, unit]) > MAX_SEED_CHARS:
                    break
                window.append(unit)
            refs = tuple(u.ref for u in window)
            if refs and refs not in picked:
                picked.append(refs)
        per_doc.append(picked)
    return [Seed("guidance", refs) for refs in _interleave(per_doc)]


def _interleave[T](lists: list[list[T]]) -> list[T]:
    result: list[T] = []
    for i in range(max((len(items) for items in lists), default=0)):
        result += [items[i] for items in lists if i < len(items)]
    return result
