# Lex

Compliance Q&A over the EU AI Act, the GDPR and official EDPB and Commission
guidance, where every claim cites the exact article, paragraph or point.

**Status:** under construction. [PLAN.md](PLAN.md) describes the architecture,
the evaluation methodology and the phases; this README will be completed in
Phase 13.

## Development

Requirements: Docker (with Compose), [uv](https://docs.astral.sh/uv/) and `make`.

```bash
cp .env.example .env
make up                              # Postgres + API in Docker
curl http://127.0.0.1:8000/health    # {"status":"ok","version":"0.1.0"}
```

| Command | What it does |
|---|---|
| `make dev` | Postgres in Docker, API locally with auto-reload |
| `make test` | Unit and integration tests (integration tests start Postgres via Docker) |
| `make lint` | ruff, format check, mypy `--strict` |
| `make fmt` | Format and auto-fix |
| `make down` | Stop the stack (keeps the database volume) |

Set up the git hooks once with `uv run --project backend pre-commit install`.

## Sources

The corpus is listed in [data/sources.yaml](data/sources.yaml): the consolidated AI Act
(as amended by Regulation (EU) 2026/1744) and GDPR for articles and annexes, and the acts
as published in the Official Journal for recitals. The Formex XML of each is committed in
`data/snapshots/` with sha256 hashes in `data/snapshots/manifest.json`, so ingestion runs
offline and everyone parses the same text. See
[ADR-0002](docs/adr/0002-sources-formex-via-cellar.md).

| Command | What it does |
|---|---|
| `make fetch` | Download the sources again from Cellar and report which changed (network) |
| `uv run --project backend lex parse gdpr` | Parse a snapshot and print unit counts |
| `uv run --project backend lex parse gdpr --dump --ref gdpr/art-17` | Print one unit's tree, citations and text |

EU legal texts are reused under the Commission's reuse policy (Decision 2011/833/EU);
only the Official Journal versions are authentic, and consolidated texts are documentation.

Architecture decisions are recorded in [docs/adr](docs/adr/).

## License

[MIT](LICENSE)
