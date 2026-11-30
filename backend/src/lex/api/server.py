"""``lex-api`` entry point: run the API under uvicorn with our logging setup."""

import argparse

import uvicorn

from lex.core.logging import configure_logging
from lex.core.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Lex API server.")
    parser.add_argument("--reload", action="store_true", help="restart on code changes (dev)")
    args = parser.parse_args()

    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    uvicorn.run(
        "lex.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=args.reload,
        log_config=None,  # keep our handlers; uvicorn would otherwise install its own
        # The client address (the rate limits' key) follows X-Forwarded-For only from
        # the reverse proxy.
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
    )
