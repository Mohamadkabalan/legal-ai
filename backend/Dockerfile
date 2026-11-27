# syntax=docker/dockerfile:1

# Multi-stage build: dependencies are resolved from uv.lock in a builder stage;
# the runtime image holds only the virtualenv, migrations, config and an unprivileged user.
# Build context: the repo root (see docker-compose.yml and .dockerignore).

ARG PYTHON_IMAGE=python:3.13.18-slim-trixie

FROM astral/uv:0.13.10 AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first, so code changes don't invalidate this layer.
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY backend/src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM ${PYTHON_IMAGE} AS runtime
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LEX_API_HOST=0.0.0.0 \
    LEX_MODEL_CACHE_DIR=/app/.cache/models \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1
RUN groupadd --system --gid 10001 lex \
    && useradd --system --uid 10001 --gid lex --no-create-home --shell /usr/sbin/nologin lex
WORKDIR /app
# Models are downloaded at first use into a volume mounted here; a new named volume
# copies this directory's ownership, so the unprivileged user can write to it.
RUN mkdir -p /app/.cache && chown lex:lex /app/.cache
COPY --from=builder /app/.venv /app/.venv
COPY backend/alembic.ini ./
COPY backend/migrations ./migrations
COPY config ./config
COPY backend/docker/entrypoint.sh /usr/local/bin/entrypoint.sh

USER lex
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
