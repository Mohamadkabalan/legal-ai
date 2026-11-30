# 0007. Trace with OpenTelemetry, and view the traces in Arize Phoenix

- **Status:** accepted
- **Date:** 2026-11-30

## Context

An answer passes through a rewrite, three searches, fusion, reranking, a gate and a
streamed generation, any of which can be slow, degrade or fail, and two of which cost
money. To find out why an answer was slow, refused or expensive, each request needs one
trace with every stage, the LLM calls with their model, tokens and cost, and log lines
that lead to it. The project runs on one VM, with no observability budget, and the brief
asked for self-hosted tools.

## Decision

- **OpenTelemetry for the instrumentation** (`lex/core/telemetry.py`). FastAPI's
  instrumentation gives the request span; Lex's own spans cover the stages (`lex.query`,
  `lex.rewrite`, `lex.retrieve` with `.vector`, `.keyword` and `.refs`, `lex.fuse`,
  `lex.rerank`, `lex.gate`, `lex.generate`, `lex.citations.validate`). LLM spans carry
  OpenInference attributes (model, token counts, cost, prompt version), and the Anthropic
  SDK's own span for each API call nests under them. Spans go out over OTLP/HTTP, set with
  the standard `OTEL_*` variables; every log line carries the trace and span IDs.
- **Arize Phoenix as the viewer**, in Docker Compose (`arizephoenix/phoenix:version-22.1.0-
  nonroot`), storing its data in its own database (`phoenix`) on the shared Postgres
  server. A one-shot `phoenix-db` service creates that database, and the API waits for
  Phoenix to be healthy so that no early span is lost.
- **Content stays off the spans outside dev.** Prompts and answers are put on LLM spans
  only when `LEX_TRACE_CONTENT` is on, by default in dev only, because users may paste
  personal data. Lex's own spans never carry the question, only its hash and length.
- **Phoenix runs without its own authentication** (`PHOENIX_ENABLE_AUTH=false`). Phoenix
  22 requires a login and API keys when it listens beyond loopback, as it does in a
  container; its port is published on 127.0.0.1 only, and in production it will not be
  published at all and will be reached through an SSH tunnel (PLAN.md, section 9.7).

## Alternatives considered

- **Langfuse**: also self-hostable and LLM-aware, but it needs ClickHouse, Redis and object
  storage besides Postgres: four services for one VM.
- **Jaeger or Grafana Tempo**: general tracing, without the LLM view (prompts, tokens,
  costs) that makes Phoenix useful here.
- **A hosted service** (LangSmith, Honeycomb, Datadog): data leaves the VM, and it costs
  money or has free-tier limits.
- **Logs only**: no timing tree, so slow stages and their causes are guesswork.
- **Phoenix with authentication on**: a second credential to provision and rotate for a
  service no one outside the machine can reach.

## Consequences

- Phoenix is under the Elastic License 2.0, not an OSI licence. Self-hosting it is
  allowed; because the instrumentation is plain OTLP, another backend can replace it by
  changing `OTEL_EXPORTER_OTLP_ENDPOINT`.
- The OpenTelemetry instrumentation for SQLAlchemy supports versions below 2.1 only, and
  Lex uses 2.1, so database queries have no spans of their own; the `lex.retrieve.*`
  spans time each search instead.
- Phoenix's first start runs its migrations, which took about two minutes on the
  development laptop; later starts take seconds.
- If Phoenix is ever exposed beyond the machine, its authentication must be turned on
  first, with an API key in `OTEL_EXPORTER_OTLP_HEADERS`.
