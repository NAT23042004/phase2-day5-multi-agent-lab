"""Tracing helpers for LangSmith and Langfuse.

LangSmith: Set LANGSMITH_API_KEY and LANGSMITH_TRACING=true in .env.
          Wrap operations with langsmith.trace() for detailed spans.

Langfuse: Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env.
          Pass callback handler to graph.invoke().
"""

import logging
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)


def get_langfuse_callbacks() -> list[Any]:
    """Return Langfuse callback handlers for LangGraph/LangChain."""
    settings = get_settings()
    callbacks: list[Any] = []

    if settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            from langfuse import Langfuse

            langfuse_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            callbacks.append(langfuse_client)
            logger.info("Langfuse tracing enabled")
        except ImportError:
            logger.warning("langfuse package not installed. Run: uv add langfuse")

    return callbacks


def configure_langsmith() -> None:
    """Configure LangSmith tracing env vars for auto-tracing."""
    settings = get_settings()
    if settings.langsmith_api_key:
        import os

        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        logger.info("LangSmith tracing configured for project: %s", settings.langsmith_project)


def traceable(name: str | None = None) -> Callable:
    """Decorator to trace a function with LangSmith.

    Usage:
        @traceable("my_function")
        def my_function():
            ...
    """
    try:
        from langsmith.run_trees import traceable as ls_traceable

        return ls_traceable(name=name)
    except ImportError:
        # No langsmith installed — return no-op decorator
        def noop_decorator(func: Callable) -> Callable:
            return func
        return noop_decorator


@contextmanager
def trace_span(name: str, inputs: dict[str, Any] | None = None) -> None:  # type: ignore[return-type]
    """Trace a span with LangSmith.

    Usage:
        with trace_span("my_operation", inputs={"key": "value"}):
            # do work
    """
    settings = get_settings()
    if not settings.langsmith_api_key:
        yield
        return

    try:
        import langsmith

        with langsmith.trace(name=name, inputs=inputs or {}):
            yield
    except ImportError:
        logger.warning("langsmith not installed. Run: uv add langsmith")
        yield
