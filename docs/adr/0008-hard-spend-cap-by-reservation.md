# 0008. Enforce a hard daily spend cap by reserving each call's worst case

- **Status:** accepted
- **Date:** 2026-11-30

## Context

The public demo answers anonymous questions with a paid LLM. A bug, a crawler or a
determined user could otherwise run up an unbounded bill. The cap must hold under
concurrency (several answers streaming at once), when a call's cost is unknown (a
timeout, a broken stream, a crash), and across restarts. Per-IP rate limits help but do
not bound spend: addresses are cheap.

## Decision

- **Every LLM call reserves its worst-case cost before it is made**
  (`lex/llm/ledger.py`, ADR-0004): the input bounded by its UTF-8 bytes, plus
  `max_tokens` of output, for every model in the fallback chain. The reservation is a row
  in `llm_calls`, inserted in a transaction that holds an advisory lock while it adds up
  today's spend (UTC); if the reservation would take the day past
  `LEX_DAILY_SPEND_CAP_USD`, the call is not made.
- **After the call**, the reservation is replaced by the actual cost. A call whose cost
  is unknown keeps its reservation, so the cap holds even then.
- **The API refuses early when the day is spent:** `POST /query` answers 503
  `budget_exhausted` before streaming when today's spend has reached the cap; a call
  refused mid-answer ends the stream with an `error` event of the same code. The default
  cap is $5 a day (PLAN.md, Q6).
- **A second line of defence** outside the code: per-IP limits (10 questions a minute,
  100 a day) and a spend limit on the API key's workspace in the provider's console
  (`docs/DEPLOY.md`, Phase 12).

## Alternatives considered

- **Counting actual costs only**: concurrent calls each see room under the cap, all
  proceed, and together pass it; a timeout's cost is never counted.
- **An in-memory counter**: lost on restart, and wrong with more than one process.
- **The provider's console limit alone**: coarse (monthly), and when it trips every
  request fails with a provider error rather than a clear message.
- **Token counting before each call** (a counting API round trip): tighter reservations,
  but one more network call per LLM call; the byte bound is safe and free.

## Consequences

- Reservations are pessimistic: a generation call reserves its whole `max_tokens`
  (16,000 tokens, about $0.32 on Claude Opus 5.5) and the fallback model's too, so near
  the cap a request can be refused although its actual cost would have fitted.
- Every call costs two small writes to Postgres, serialised by the lock; at demo volumes
  this is negligible.
- The eval harness uses the same mechanism in memory (`--max-cost-usd`), since it runs
  without the API.
