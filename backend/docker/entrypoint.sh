#!/bin/sh
# Apply migrations, then replace this shell with the API server.
# Running migrations at start is fine for the single-instance deployment in PLAN.md.
set -eu

alembic upgrade head
exec lex-api "$@"
