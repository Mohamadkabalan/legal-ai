SHELL := /bin/bash
.DEFAULT_GOAL := help

BACKEND := backend
# Local commands read the repo-root .env (see .env.example).
UV_ENV := uv run --env-file ../.env
# lex-eval runs on the host from the repo root, so datasets, reports and the LLM cache
# (.cache/lex/) are written to the working tree.
LEX_EVAL := uv run --project $(BACKEND) lex-eval
LEX_EVAL_ENV := uv run --project $(BACKEND) --env-file .env lex-eval

.PHONY: help up down logs dev migrate fetch ingest llm-smoke search-bench dataset validate-dataset \
	review eval-retrieval calibrate eval label agreement ask test lint fmt

help: ## List targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-17s %s\n", $$1, $$2}'

.env:
	@echo "Missing .env. Create it with: cp .env.example .env" >&2; exit 1

up: ## Build and start the stack in Docker, waiting until healthy
	docker compose up --build --detach --wait

down: ## Stop the stack (keeps the database volume)
	docker compose down

logs: ## Follow container logs
	docker compose logs --follow

dev: .env ## Postgres in Docker, API locally with auto-reload and readable logs
	docker compose up --detach --wait db
	cd $(BACKEND) && $(UV_ENV) alembic upgrade head
	cd $(BACKEND) && LEX_LOG_FORMAT=console $(UV_ENV) lex-api --reload

migrate: .env ## Apply migrations to the local database
	cd $(BACKEND) && $(UV_ENV) alembic upgrade head

fetch: ## Download the source documents into data/snapshots/ and report what changed
	uv run --project $(BACKEND) lex fetch

ingest: ## Load the snapshots into the running stack and embed them (first run downloads the model)
	docker compose exec -T api lex ingest

llm-smoke: ## Make two small, billed LLM calls with the key in .env (about a cent)
	docker compose exec -T api lex llm-smoke

search-bench: ## Time each retrieval stage over the sample questions (ARGS=--no-rewrite: no LLM)
	docker compose exec -T api lex search-bench evals/datasets/latency-queries.txt $(ARGS)

dataset: .env ## Generate the golden dataset with the LLM (billed: an estimated $5-15; no database)
	$(LEX_EVAL_ENV) generate $(ARGS)

validate-dataset: ## Check the golden dataset against its schema, the frozen corpus and the quotas
	$(LEX_EVAL) validate

review: ## Review the golden dataset item by item (approve, edit, reject, note)
	$(LEX_EVAL) review $(ARGS)

eval-retrieval: .env ## Retrieval metrics on the test split (needs make up and make ingest; ARGS=--split dev)
	$(LEX_EVAL_ENV) retrieval $(ARGS)

calibrate: .env ## Calibrate the confidence gate on the dev split (ARGS="--write config/gate.yaml")
	$(LEX_EVAL_ENV) calibrate $(ARGS)

eval: .env ## Answer and retrieval metrics on the test split (billed: an estimated $11 uncached; ARGS=--limit 5)
	$(LEX_EVAL_ENV) run $(ARGS)

label: ## Label 30 answers of a run by hand, blind to the judges (RUN=<run_id>; resumable)
	$(LEX_EVAL) label --run $(RUN) $(ARGS)

agreement: .env ## Judge agreement with the labels, and judge self-consistency (billed; RUN=<run_id>)
	$(LEX_EVAL_ENV) agreement --run $(RUN) $(ARGS)

ask: ## Answer a question with citations in the running stack (billed: a few cents; Q="...")
	docker compose exec -T api lex ask "$(Q)" $(ARGS)

test: ## Run unit and integration tests (integration tests need Docker)
	cd $(BACKEND) && uv run pytest

lint: ## Lint, check formatting and type-check
	cd $(BACKEND) && uv run ruff check . && uv run ruff format --check . && uv run mypy

fmt: ## Format and auto-fix lint issues
	cd $(BACKEND) && uv run ruff format . && uv run ruff check --fix .
