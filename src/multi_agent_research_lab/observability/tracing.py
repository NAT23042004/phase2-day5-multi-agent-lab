"""Tracing hooks for LangSmith and Langfuse.

LangSmith: Works automatically with LangGraph when LANGSMITH_API_KEY and
LANGSMITH_TRACING=true are set in .env.

Langfuse: Requires langfuse package and callback handler passed to graph.invoke().

This module provides helpers to get the appropriate callbacks.
"""

import logging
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
    """Configure LangSmith tracing (called automatically by LangGraph).

    Ensure these env vars are set in .env:
    - LANGSMITH_API_KEY
    - LANGSMITH_TRACING=true
    - LANGSMITH_PROJECT (optional, defaults to multi-agent-research-lab)
    """
    settings = get_settings()
    if settings.langsmith_api_key:
        import os

        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        logger.info("LangSmith tracing configured for project: %s", settings.langsmith_project)
