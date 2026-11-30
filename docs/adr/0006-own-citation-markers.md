# 0006. Cite sources with our own [S#] handles, validated as they stream

- **Status:** accepted
- **Date:** 2026-11-30

## Context

Every claim in a Lex answer must cite the exact article, paragraph, point, recital or
guidance paragraph it rests on, and link to the source with the cited span highlighted.
A citation must never point at text the model was not given, and an answer must not cite
a source for something it does not say. Answers stream to the user as they are written.

The chunks retrieval returns already carry what a citation needs: a stable ID, a citation
label ("Art. 17(3) GDPR"), the version date, and character offsets into the document's
canonical text, which drive the highlight. Lex supports two providers, Anthropic and
OpenAI, behind one thin interface (ADR-0004).

## Decision

- **Handles.** The generator sees the context as `<source id="S1" ref="Art. 17(3) GDPR"
  document="GDPR" kind="article" version="2016-05-04">…</source>`, and is told to end every
  sentence about the law with the handles of the sources that support it: `[S1]`,
  `[S2][S5]` (`lex/generation/prompts.py`). Handles are short and positional, so models
  copy them reliably; the server maps each one to its chunk.
- **Validation while streaming.** `CitationFilter` (`lex/generation/citations.py`) sits
  between the LLM stream and the client. It holds back a marker that has opened but not
  closed (`[S`), normalises `[S1, S4]` to `[S1][S4]`, and drops any handle that is not one
  of the sources given, counting it as a citation violation. The client therefore only
  ever receives citations of retrieved chunks.
- **The refusal sentinel.** A reply that starts with `INSUFFICIENT_SOURCES:` is detected
  in its first characters, before anything is streamed, and becomes a `no_support`
  refusal with the model's reason.
- **Regeneration.** An answer with no valid citation at all is regenerated once, with a
  note that the last answer cited nothing, after a `reset` event tells the client to
  discard the text so far. If the second answer cites nothing either, the run ends in a
  `no_support` refusal.
- **Granularity.** A citation names a chunk; the source viewer highlights the chunk's span.
  Highlighting the exact supporting sentence inside a chunk is tracked as PLAN-1.
- **Records.** The assistant message stores each citation with its handle, chunk ID,
  citation label and a snapshot of the cited text, so an old answer still shows what was
  cited after the corpus changes.

## Alternatives considered

- **The provider's native citations** (Anthropic's citations feature, which returns the
  cited passages of document content blocks). They would give quote-level spans, but only
  for one of the two providers, so the OpenAI path would need a second citation scheme,
  and the evals would compare two mechanisms instead of two models. Comparing them against
  these handles stays an experiment, tracked as PLAN-2.
- **Chunk UUIDs in the prompt.** Models copy long opaque IDs less reliably than short
  handles, and a mistyped UUID is harder to tell from an invented one.
- **Validating after the stream ends.** Simpler, but the user would see invalid markers
  until the end, or the whole answer would have to wait for its last token.
- **Structured output (an answer as JSON segments with citation lists).** Exact, but it
  cannot be streamed as readable text, and long legal answers fit badly in JSON strings.

## Consequences

- Citation validity is enforced in code, not trusted to the model: a citation always
  points at a retrieved chunk. Whether that chunk supports the claim is a separate
  question, measured by the faithfulness and citation-accuracy judges (Phase 9).
- The filter holds back at most 40 characters at a time, so streaming stays smooth.
- Dropped markers can leave a stray space ("the controller ."); the counts of violations
  per answer show how often that happens.
- The rules live in one system prompt (`generate-v1`); a change to it changes the LLM
  cache key and must be re-evaluated.
