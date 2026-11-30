"""Golden items for tests."""

from datetime import UTC, datetime
from typing import Any

from lex.evals.dataset import (
    CATEGORIES,
    INJECTION_ITEMS,
    QUOTAS,
    GoldenItem,
    dev_counts,
)

CREATED = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


def item(**fields: Any) -> GoldenItem:
    """A valid single-article item; ``fields`` override any field."""
    category = fields.get("category", "single_article")
    defaults: dict[str, Any] = {
        "id": "item-001",
        "split": "test",
        "category": category,
        "question": "Do we have to delete a customer's data when they ask?",
        "answerable": category != "unanswerable",
        "expected_sources": [] if category == "unanswerable" else [["gdpr/art-17/par-3"]],
        "reference_answer": "Yes, unless an exception in Art. 17(3) GDPR applies.",
        "key_points": ["Erasure on request, subject to Art. 17(3) GDPR."],
        "provenance": {
            "generator": "fake-model",
            "prompt_version": "gen-v1",
            "seed_refs": ["gdpr/art-17"],
            "created_at": CREATED,
        },
    }
    if category == "unanswerable":
        defaults["unanswerable_kind"] = "out_of_scope"
    if category == "follow_up":
        defaults["history"] = [
            {"role": "user", "content": "Can customers ask us to delete their data?"},
            {"role": "assistant", "content": "Yes, under Art. 17(1) GDPR."},
        ]
    return GoldenItem.model_validate({**defaults, **fields})


def full_set() -> list[GoldenItem]:
    """120 items that meet every quota and the split."""
    items = []
    dev = dev_counts(dict(QUOTAS))
    for category in CATEGORIES:
        for n in range(QUOTAS[category]):
            extra: dict[str, Any] = {}
            if category == "unanswerable":
                kind = "prompt_injection" if n < INJECTION_ITEMS else "out_of_scope"
                extra["unanswerable_kind"] = kind
            items.append(
                item(
                    id=f"{category.replace('_', '-')}-{n + 1:03d}",
                    category=category,
                    split="dev" if n < dev[category] else "test",
                    **extra,
                )
            )
    return items
