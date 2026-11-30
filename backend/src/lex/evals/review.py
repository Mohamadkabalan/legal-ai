"""Reviewing the golden dataset by hand (``lex-eval review``; PLAN.md, section 8.2).

Items are shown one at a time with the text of their expected sources, so each can be
checked against the law. The reviewer approves, edits (in ``$EDITOR``), rejects or
annotates it; the file is saved after every decision, so a review can stop and resume at
any point. Rejected items stay in the file and are excluded from runs.
"""

import textwrap
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import ValidationError

from lex.evals.corpus import Corpus
from lex.evals.dataset import GoldenItem, Review, load_dataset, save_dataset

EDITABLE = ("history", "question", "expected_sources", "reference_answer", "key_points", "tags")
"""Fields the reviewer may edit. The id, split, category and provenance stay fixed."""

SOURCE_CHARS = 2500
"""Characters of each expected source shown; enough to check most paragraphs."""

ACTIONS = "[a]pprove  [e]dit  [r]eject  [n]ote  [s]kip  [q]uit"


class ReviewIO(Protocol):
    def show(self, text: str) -> None: ...

    def ask(self, prompt: str) -> str: ...

    def edit(self, text: str) -> str | None:
        """The text after editing, or ``None`` when the editor was closed without saving."""
        ...


def review(
    path: Path,
    corpus: Corpus,
    reviewer: str,
    io: ReviewIO,
    item_ids: Sequence[str] = (),
) -> dict[str, int]:
    """Review the unreviewed items (or the items ``item_ids``, whatever their status).

    Returns how many items got each decision in this session.
    """
    dataset = load_dataset(path)
    queue = (
        [dataset.item(i) for i in item_ids]
        if item_ids
        else [item for item in dataset.items if item.review.status == "unreviewed"]
    )
    decided = {"approved": 0, "edited": 0, "rejected": 0, "skipped": 0}
    for n, item in enumerate(queue, start=1):
        io.show(render_item(item, corpus, f"{n} of {len(queue)}"))
        index = dataset.items.index(item)
        while True:
            action = io.ask(ACTIONS).strip().lower()[:1]
            if action == "q":
                return decided
            if action == "s":
                decided["skipped"] += 1
                break
            if action == "n":
                note = io.ask("note").strip()
                if note:
                    notes = _notes(item.review.notes, note)
                    review = item.review.model_copy(update={"notes": notes})
                    item = item.model_copy(update={"review": review})
                    dataset.items[index] = item
                    save_dataset(path, dataset)
                continue
            if action == "a":
                item = _with_review(item, "approved", reviewer)
            elif action == "r":
                item = _with_review(item, "rejected", reviewer, io.ask("reason (optional)").strip())
            elif action == "e":
                edited = _edit(item, corpus, io)
                if edited is None:
                    continue
                item = _with_review(edited, "edited", reviewer)
            else:
                io.show(f"unknown choice {action!r}")
                continue
            decided[item.review.status] += 1
            dataset.items[index] = item
            save_dataset(path, dataset)
            break
    return decided


def _with_review(
    item: GoldenItem, status: str, reviewer: str, note: str | None = None
) -> GoldenItem:
    """The item with a decision: its status, who made it and when, and any note."""
    review = Review.model_validate(
        {
            "status": status,
            "reviewer": reviewer,
            "reviewed_at": datetime.now(UTC),
            "notes": _notes(item.review.notes, note),
        }
    )
    return item.model_copy(update={"review": review})


def _notes(existing: str | None, note: str | None) -> str | None:
    return "\n".join(n for n in (existing, note) if n) or None


def _edit(item: GoldenItem, corpus: Corpus, io: ReviewIO) -> GoldenItem | None:
    """Edit the item's editable fields until they are valid, or ``None`` if abandoned."""
    fields = item.model_dump(mode="json", include=set(EDITABLE))
    text = yaml.safe_dump(
        {name: fields[name] for name in EDITABLE}, sort_keys=False, allow_unicode=True, width=100
    )
    while True:
        edited = io.edit(text)
        if edited is None or edited == text:
            io.show("unchanged")
            return None
        try:
            changes: Any = yaml.safe_load(edited)
            if not isinstance(changes, dict) or set(changes) - set(EDITABLE):
                raise ValueError(f"keep exactly the fields {', '.join(EDITABLE)}")
            updated = GoldenItem.model_validate({**item.model_dump(mode="json"), **changes})
            if unknown := [ref for ref in updated.refs() if ref not in corpus.units]:
                raise ValueError(f"refs not in the corpus: {', '.join(unknown)}")
        except (yaml.YAMLError, ValidationError, ValueError) as error:
            io.show(f"not saved: {error}")
            if io.ask("edit again? [y/n]").strip().lower() != "y":
                return None
            text = edited
            continue
        return updated


def render_item(item: GoldenItem, corpus: Corpus, position: str) -> str:
    kind = f", {item.unanswerable_kind}" if item.unanswerable_kind else ""
    lines = [
        f"\n=== {item.id} ({position}) ===",
        f"{item.category}{kind} · {item.split} · {item.review.status}",
    ]
    if item.provenance.seed_refs:
        lines.append(f"seed: {', '.join(item.provenance.seed_refs)}")
    if item.review.notes:
        lines.append(f"notes: {item.review.notes}")
    if item.history:
        lines.append("\nHistory:")
        lines += [_wrap(f"{turn.role}: {turn.content}", "  ") for turn in item.history]
    lines += [
        "\nQuestion:",
        _wrap(item.question, "  "),
        "\nReference answer:",
        _wrap(item.reference_answer, "  "),
        "\nKey points:",
    ]
    lines += [_wrap(f"{n}. {point}", "  ") for n, point in enumerate(item.key_points, start=1)]
    if item.expected_sources:
        lines.append("\nExpected sources (a group is satisfied by any of its refs):")
        for n, group in enumerate(item.expected_sources, start=1):
            labels = " or ".join(f"{ref} = {_label(corpus, ref)}" for ref in group)
            lines.append(_wrap(f"{n}. {labels}", "  "))
        lines.append("\nSource text:")
        for ref in item.refs():
            unit = corpus.units.get(ref)
            if unit is None:
                lines.append(f"  -- {ref}: NOT IN THE CORPUS --")
                continue
            text = " ".join(unit.text.split())
            if len(text) > SOURCE_CHARS:
                text = text[:SOURCE_CHARS] + " [...]"
            lines += [f"  -- {unit.citation_label} --", _wrap(text, "    ")]
    return "\n".join(lines)


def _label(corpus: Corpus, ref: str) -> str:
    unit = corpus.units.get(ref)
    return unit.citation_label if unit else "NOT IN THE CORPUS"


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)
