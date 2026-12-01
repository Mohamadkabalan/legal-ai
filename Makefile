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
	review eval-retrieval calibrate eval label agreement experiments ci-subset eval-fast baseline \
	gate variance ask test lint fmt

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

experiments: .env ## The pre-registered experiments, then docs/EXPERIMENTS.md (billed: an estimated $55 uncached)
	$(LEX_EVAL_ENV) experiments $(ARGS)

ci-subset: ## Choose the 20 dev items of the CI gate and write evals/datasets/ci_subset.txt
	$(LEX_EVAL) ci-subset --write $(ARGS)

eval-fast: .env ## The answer eval on the CI subset only (billed: an estimated $2.70 uncached)
	$(LEX_EVAL_ENV) run --split dev --subset evals/datasets/ci_subset.txt --no-injection $(ARGS)

baseline: .env ## Run the CI subset and rewrite evals/baselines/ci.json (review the diff)
	$(LEX_EVAL_ENV) baseline --update $(ARGS)

gate: .env ## The CI regression gate: the CI subset against the baseline
	$(LEX_EVAL_ENV) gate $(ARGS)

variance: .env ## Set the gate's thresholds from 3 uncached runs of the CI subset (billed: an estimated $8)
	$(LEX_EVAL_ENV) variance --write $(ARGS)

ask: ## Answer a question with citations in the running stack (billed: a few cents; Q="...")
	docker compose exec -T api lex ask "$(Q)" $(ARGS)

test: ## Run unit and integration tests (integration tests need Docker)
	cd $(BACKEND) && uv run pytest

lint: ## Lint, check formatting and type-check
	cd $(BACKEND) && uv run ruff check . && uv run ruff format --check . && uv run mypy

fmt: ## Format and auto-fix lint issues
	cd $(BACKEND) && uv run ruff format . && uv run ruff check --fix .
