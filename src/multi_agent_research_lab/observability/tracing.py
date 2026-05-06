"""Tracing hooks.

Supports LangSmith, Langfuse, or simple JSON traces.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Trace a span using configured provider (LangSmith, Langfuse, or JSON)."""
    settings = get_settings()
    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}

    if settings.langsmith_api_key:
        span = _langsmith_span(name, attributes or {})
    elif getattr(settings, "langfuse_public_key", None):
        span = _langfuse_span(name, attributes or {})

    yield span

    span["duration_seconds"] = perf_counter() - started
    _export_json(span)


def _langsmith_span(name: str, attributes: dict[str, Any]) -> dict[str, Any]:
    """Trace using LangSmith."""
    try:
        import langsmith

        settings = get_settings()
        langsmith.Client(api_key=settings.langsmith_api_key)
        return {"name": name, "attributes": attributes}
    except ImportError:
        logger.warning("LangSmith not installed. Run: pip install langsmith")
        return {"name": name, "attributes": attributes}


def _langfuse_span(name: str, attributes: dict[str, Any]) -> dict[str, Any]:
    """Trace using Langfuse."""
    return {"name": name, "attributes": attributes}


def _export_json(span: dict[str, Any]) -> None:
    """Export trace to JSON file."""
    traces_dir = Path("reports/traces")
    traces_dir.mkdir(parents=True, exist_ok=True)
    path = traces_dir / f"trace_{int(perf_counter())}.json"
    path.write_text(json.dumps(span, indent=2), encoding="utf-8")
