# 0002. Sources: Formex XML from Cellar, consolidated articles, OJ recitals, committed snapshots

- **Status:** accepted
- **Date:** 2026-11-27

## Context

Lex cites the exact article, paragraph or point and highlights the cited span, so it
needs the legal texts with their structure intact, and it needs the same text for every
run so that evaluation numbers can be reproduced.

Checked on 2026-11-27:

- EUR-Lex's HTML pages (`eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:…`)
  answer scripted clients with HTTP 202 and an empty body (a bot challenge).
- Cellar, the Publications Office repository behind EUR-Lex, serves the same documents
  by content negotiation on `https://publications.europa.eu/resource/celex/{CELEX}`.
  With `Accept: application/zip;mtype=fmx4` it answers 303 with a link to a zip of
  Formex 4 XML files. It answers 400 if `Accept-Language` is missing.
- The redirect points to a plain-HTTP URL. The same URL works over HTTPS.
- The zip is generated per request, so its bytes change between downloads while the
  XML files inside do not (verified by downloading twice and comparing hashes).
- Formex marks up the structure explicitly: `ARTICLE`, `PARAG`, `ALINEA`, `LIST`/`ITEM`,
  `CONSID` for recitals, `ANNEX` or `CONS.ANNEX` for annexes.
- The AI Act was amended by Regulation (EU) 2026/1744. Cellar has the consolidated
  version `02024R1689-20260727`. Consolidated texts contain no recitals.
- The consolidated GDPR (`02016R0679-20160504`) includes the 2018 English corrigendum
  (OJ L 127, 23.5.2018, p. 2), but the OJ act does not. Of that corrigendum's 15
  corrections, one changes a recital (recital 71); the others change articles.
  Cellar returned no English version of the other corrigenda it knows for either act
  (GDPR `R(01)` and `R(03)`, AI Act `R(01)` and `R(02)`).

## Decision

- **Format and transport.** `lex fetch` downloads Formex from Cellar by content
  negotiation, with an identifying User-Agent, one request at a time, a pause between
  documents, retries with exponential backoff that honour `Retry-After`, and redirects
  accepted only to `publications.europa.eu` and upgraded to HTTPS. EUR-Lex remains the
  link shown to people (`official_url` in `data/sources.yaml`).
- **Which texts.** Articles and annexes come from the consolidated text, which is the
  law as it applies today. Recitals come from the act as published in the Official
  Journal, as separate documents (`ai-act-recitals`, `gdpr-recitals`). The recitals of
  Regulation (EU) 2026/1744 are a document of their own, because they explain the 2026
  changes.
- **Corrections.** A correction that the source files lack is declared in
  `data/sources.yaml` next to its source (unit ref, old text, new text, and where it was
  published) and applied after parsing. The old text must occur exactly once in that
  unit, so a correction that stops applying fails loudly. The only one today is the
  GDPR recital 71 corrigendum.
- **Snapshots.** The unpacked XML files are committed in `data/snapshots/<slug>/`, byte
  for byte as served. `data/snapshots/manifest.json` records each file's sha256 and a
  snapshot hash equal to `LC_ALL=C sha256sum * | sha256sum` in the snapshot directory.
  Ingestion reads only snapshots and refuses files that do not match the manifest.
  A download replaces a snapshot only after it parses, and re-fetching unchanged content
  leaves the manifest untouched, so `lex fetch` produces a git diff only when a source
  really changed.
- **Parsing.** The parser accepts only the Formex elements it knows and raises an error
  on anything else, so a format change cannot silently drop text. Tests check that the
  letters and digits of the parsed text equal those of the source XML, minus footnotes.

## Alternatives considered

- **EUR-Lex HTML.** Blocked for scripted clients, and its CSS classes would have to be
  reverse-engineered to recover the structure.
- **PDF.** Structure would have to be inferred from layout; footnotes, headers and
  hyphenation make that error-prone.
- **Cellar XHTML.** Available, but its structure is presentational. Formex is the
  publisher's structured master format.
- **Only the original OJ acts.** Simpler (one document per regulation, with recitals),
  but the AI Act articles would be out of date since 27 July 2026.
- **Fetching at ingest time instead of committing snapshots.** Reproducibility would
  depend on Cellar's availability and on content not changing between a run and its
  reproduction. The snapshots total about 2.2 MB.
- **Applying corrigenda by parsing the corrigendum documents.** More general, but the
  "for … read …" format would need its own parser for one correction that applies.

## Consequences

- Reviewers and CI parse exactly the committed text; network access is needed only to
  refresh sources.
- Pre-commit hooks skip `data/snapshots/` and git does not convert line endings there
  (`.gitattributes`), because either would change the bytes and break the hashes.
- Consolidated texts are documentation, not the authentic law. The UI and answers show
  each document's version date, and articles prevail over recitals.
- When the GDPR omnibus is adopted (PLAN-7), the GDPR entry moves to the new
  consolidated version, and its recitals get their own document like the AI omnibus's.
- EU institution content is reusable with attribution under Commission Decision
  2011/833/EU; the `NOTICE` file with attribution is added in Phase 3 together with the
  guidance documents.
