# 0009. Evaluate stages separately, with validated judges, paired comparisons and a variance-calibrated CI gate

- **Status:** accepted
- **Date:** 2026-11-30

## Context

Lex's claims ("every statement cites a source that supports it"; "it says so when the
sources do not support an answer") need evidence, and changes to retrieval, prompts or
models must not quietly make answers worse. The constraints:

- The golden dataset is small (120 items, 80 for test) and written by an LLM, then
  reviewed by hand.
- Answer quality can only be judged for meaning, which needs an LLM judge, and the same
  model family writes, answers and judges.
- LLM output cannot be made deterministic (no sampling parameters on the current API).
- Every eval run costs money, CI included.

## Decision

- **Each stage is scored on its own.** Retrieval (recall@k, MRR@10 with a matching rule
  shared with ingestion) and answers (faithfulness, citation accuracy and validity,
  correctness, refusal rates, injection robustness) are reported separately, and every
  answer report also scores the rankings its answers used, so a regression can be traced
  to a stage. Deterministic metrics are preferred; judges are used only for meaning.
- **One pipeline.** The eval harness calls `AnswerPipeline.answer`, the function the API
  streams, in process, with the eval config injected; a test checks the two emit the same
  events.
- **Judges are validated, not trusted.** Rubrics are files embedded verbatim, with their
  digest in the cache key; two rules are enforced in code (an uncited claim is
  unsupported; every key point is labelled once). A human labels 30 answers blind, and a
  judge is accepted at Cohen's κ ≥ 0.6; its self-consistency over fresh samples is
  measured, not assumed.
- **No tuning on test.** Gate thresholds and prompt changes use the dev split; headline
  numbers come from test.
- **Uncertainty is always shown.** Every mean has a 95% bootstrap interval over items;
  every comparison is a paired bootstrap on per-item differences, and a difference is
  called significant only when its interval excludes 0.
- **Experiments are pre-registered** (`evals/experiments.yaml`): one factor at a time
  from the default config, the same test items for every variant, each answer-level
  variant with its own dev-calibrated confidence gate. Tables in `docs/EXPERIMENTS.md`
  are generated from report JSON, each row naming its run ID and command.
- **Reproducibility through the LLM cache.** Every call goes through a SQLite cache keyed
  by the full request; an immediate re-run spends $0.00 and reproduces every metric, and
  publishing the cache lets others do the same. Repeated judge samples get their own
  cache entries, so self-consistency reproduces too.
- **The CI gate is small and calibrated on noise.** 20 reviewed dev items, stratified,
  against a committed baseline whose changes are reviewed in the PR diff. A metric fails
  when it drops (false refusals: rises) by more than max(2σ, one item's worth), with σ
  measured over 3 uncached runs. Any failed item, judge error or stale baseline fails the
  gate. On PRs without the API key (forks), the gate is skipped with a notice rather than
  failed.

## Consequences

- The numbers are honest about their precision: with 67 answerable test items many
  differences will not be significant, and the gate is coarse (one of 4 refusal items is
  0.25). "No significant difference" is reported as a result.
- Cost is bounded and visible: every run has a spend cap (`--max-cost-usd`, with the same
  worst-case reservations as the API) and reports what it spent and what it would have
  cost uncached; cached CI runs on unchanged prompts are almost free.
- Self-preference remains a known bias: human review of the dataset and the judge
  validation reduce it; an optional judge from another provider would reduce it further.
- Interactions between factors are not measured.
- The gate needs upkeep: a new dataset version or subset requires `lex-eval baseline
  --update` (reviewed in the PR), and thresholds must be re-measured when the pipeline's
  variance changes (`lex-eval variance --write`).

## Alternatives considered

- **Off-the-shelf eval frameworks** (RAGAS, DeepEval): their faithfulness and relevance
  metrics are judge prompts we could not version with our rubrics or validate against
  our labels as directly, and they do not model our refusal and citation semantics.
- **One end-to-end score:** simpler, but a regression could not be traced to retrieval
  or generation.
- **A fixed gate threshold** (say, 5 points): either fires on noise or misses real
  regressions; measuring the spread decides it from data.
- **Running the full test split in CI:** about $11 a run uncached, and it would tune the
  system to the test split through repeated gating.
