# 0004. A thin LLM provider interface, with metering and caching in one client

- **Status:** accepted
- **Date:** 2026-11-27

## Context

Lex calls an LLM to rewrite questions, generate answers, judge answers and draft the
eval dataset. Claude is the default; OpenAI must work as a second provider. The brief
asks for timeouts, retries, a hard daily spend cap, and evals that can be re-run for
free. Prompts must stay visible and testable.

## Decision

- **Two operations per provider** (`lex/llm/base.py`): `structured(request, schema)`
  returns a validated Pydantic instance; `stream(request)` yields text deltas, then the
  whole completion. `AnthropicProvider` (Messages API, official `anthropic` SDK),
  `OpenAIProvider` (Responses API, official `openai` SDK) and `FakeLLM` implement them.
  Providers only translate requests, results and errors.
- **Per-role model settings in `config/models.yaml`**: model, effort, `max_tokens`
  (thinking included), timeouts. `LEX_LLM_PROVIDER` picks the provider. Code never names a
  model. No sampling parameters are sent: API version 2026-10-21 rejects them, and Claude
  Opus 5.5 always thinks, with effort as the only control.
- **Structured output through each API's JSON-schema mode** (`output_config.format`,
  Responses `text.format`), not tool calls: Claude Opus 5.5 rejects forced `tool_choice`.
- **One `LLMClient`** adds, the same way for every provider: the response cache, the spend
  ledger, the deadlines, and one restart of a stream that broke before any text. A single
  class with an explicit order is easier to follow than stacked decorators, and the
  ledger has to see each restart as its own call.
- **Retries are the SDKs'** (exponential backoff, `retry-after` honoured, `max_retries`
  3). The client adds only deadlines and the restart the SDKs cannot do: they retry a
  request, not a stream that fails after it opened.
- **Server-side fallback** on Claude: a request a model declines for policy reasons is
  retried on `claude-opus-5` within the same call (beta `server-side-fallback-2026-07-01`).
  The fallback model is named, not `"default"`, so the ledger knows every model a call can
  be billed for. Cost is the sum over `usage.iterations`, each priced at its own model.
- **The hard cap reserves the worst case.** Before each call, a row in `llm_calls`
  reserves the most the call can cost: every model in the fallback chain reads an upper
  bound on the prompt's tokens (its UTF-8 byte count plus overheads; a token is at least a
  byte) and writes `max_tokens`. The reservation runs under a Postgres advisory lock, so
  concurrent reservations never exceed the cap together. Settling replaces it with the
  actual cost; when the cost is unknown (timeout, broken stream, crash) it stays.
- **The cache is a SQLite file** keyed by the SHA-256 of everything that shapes the output
  (provider, model, effort, `max_tokens`, fallbacks, prompts, schema, prompt version). A hit
  spends nothing and keeps the original cost, so reports can show cost as if uncached.

## Alternatives considered

- LangChain or LlamaIndex: their abstractions hide the prompts and lag new API parameters.
- LiteLLM: an extra layer; it lags provider features such as `effort` and fallbacks.
- Native fallback `"default"`: Anthropic recommends it, since it routes by refusal
  category, but the set of models it may use is not part of the request, so the
  reservation could not price it. Revisit if the cap is ever priced from
  `allowed_fallback_models`.
- Counting input tokens through the APIs' token-counting endpoints: exact, but a round
  trip before every call. The byte bound costs nothing and is safe.
- One hand-written retry layer over the SDKs': duplicates their logic.

## Consequences

- Adding a provider means one adapter of about 200 lines and a config block.
- Reservations are pessimistic. Computed from the price table, a generation with a
  28 KB prompt (about 7,000 tokens) reserves $1.15 (16,000 output tokens on each of two
  models), while the planning estimate of its cost is $0.044 (PLAN.md, section 12). The
  last dollar or so of a day's cap is therefore never usable. That is the price of a cap
  that cannot be exceeded.
- When the cost of a call is unknown, the ledger counts its worst case, so reported
  spend can be higher than the providers' bills, never lower.
- An OpenAI structured call whose output fails validation loses its usage (the SDK parses
  before returning), so it keeps its reservation.
