"""OpenTelemetry tracing (PLAN.md, section 9.4).

``configure_tracing`` registers the process's tracer provider. Spans go over OTLP/HTTP
when the standard ``OTEL_EXPORTER_OTLP_ENDPOINT`` (or ``..._TRACES_ENDPOINT``) is set (to
Phoenix in Docker Compose); without it they still exist, so log lines carry trace IDs.

Lex's own spans (``lex.query``, ``lex.rewrite``, ``lex.retrieve``...) come from ``tracer``;
LLM spans carry OpenInference attributes (model, token counts, cost, prompt version), and
the Anthropic SDK's own span for each API call nests under them.
"""

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, StatusCode

tracer = trace.get_tracer("lex")
"""Lex's tracer. It follows whichever provider is registered, also when that happens later."""

_ENDPOINT_VARIABLES = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")


def configure_tracing(default_service_name: str) -> TracerProvider:
    """Register the tracer provider once per process and return it."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current
    name = os.environ.get("OTEL_SERVICE_NAME", default_service_name)
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: name}))
    if any(os.environ.get(variable) for variable in _ENDPOINT_VARIABLES):
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """A span around a stage. An exception marks it as failed and propagates."""
    with tracer.start_as_current_span(name, attributes=_clean(attributes or {})) as current:
        yield current


def set_attributes(current: Span, attributes: Mapping[str, Any]) -> None:
    current.set_attributes(_clean(attributes))


def mark_error(current: Span, description: str) -> None:
    current.set_status(StatusCode.ERROR, description)


def _clean(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """Span attributes cannot be None, and sequences must be lists of primitives."""
    clean: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        clean[key] = list(value) if isinstance(value, tuple) else value
    return clean
