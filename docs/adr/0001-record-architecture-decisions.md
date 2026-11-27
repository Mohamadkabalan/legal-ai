# 0001. Record architecture decisions

- **Status:** accepted
- **Date:** 2026-11-27

## Context

Lex is built in phases (see [PLAN.md](../../PLAN.md)), and reviewers will read the
code long after the decisions behind it were made. Several choices are
non-obvious or deviate from a typical RAG stack: Formex XML via Cellar instead of
EUR-Lex HTML, local ONNX embeddings, a hand-rolled LLM interface, and a hard
spend cap built on cost reservations. Without a record, the reasons get lost and
the decisions get relitigated.

## Decision

We keep short Architecture Decision Records in `docs/adr/`, one file per
decision, numbered sequentially and written from [the template](0000-template.md).
An ADR is written in the phase that implements its decision. A record is never
rewritten after acceptance: a changed decision gets a new ADR that supersedes it.

## Alternatives considered

- **Decisions only in PLAN.md.** PLAN.md is a plan that changes as work
  progresses. Decisions need a stable, linkable home.
- **Design notes in a wiki or in issues.** These are outside the repository, so
  reviewers cloning the repo would not see them.

## Consequences

Each phase that makes a significant choice also produces an ADR. The README links
to the ADR index, so a reviewer can trace each design decision back to its
context and the alternatives that were rejected.
