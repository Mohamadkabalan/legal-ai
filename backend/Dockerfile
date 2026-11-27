# syntax=docker/dockerfile:1

# Multi-stage build: dependencies are resolved from uv.lock in a builder stage;
# the runtime image holds only the virtualenv, migrations and an unprivileged user.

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
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM ${PYTHON_IMAGE} AS runtime
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LEX_API_HOST=0.0.0.0
RUN groupadd --system --gid 10001 lex \
    && useradd --system --uid 10001 --gid lex --no-create-home --shell /usr/sbin/nologin lex
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

USER lex
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
