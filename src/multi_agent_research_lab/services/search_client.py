"""Search client abstraction for ResearcherAgent.

Supports:
- Tavily API (requires TAVILY_API_KEY)
- Mock search for testing/offline use
"""

from enum import StrEnum

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import SourceDocument


class SearchProvider(StrEnum):
    """Supported search providers."""

    TAVILY = "tavily"
    MOCK = "mock"


class SearchClient:
    """Provider-agnostic search client."""

    def __init__(
        self,
        provider: SearchProvider = SearchProvider.TAVILY,
        api_key: str | None = None,
    ) -> None:
        settings = get_settings()
        self.provider = provider
        self.api_key = api_key or settings.tavily_api_key

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""
        if self.provider == SearchProvider.TAVILY:
            return self._search_tavily(query, max_results)
        return self._search_mock(query, max_results)

    def _search_tavily(self, query: str, max_results: int) -> list[SourceDocument]:
        """Search using Tavily API."""
        if not self.api_key:
            return self._search_mock(query, max_results)

        try:
            import tavily  # type: ignore[import-not-found]

            client = tavily.TavilyClient(api_key=self.api_key)
            results = client.search(query=query, max_results=max_results)
            return [
                SourceDocument(
                    title=r.get("title", ""),
                    url=r.get("url"),
                    snippet=r.get("content", ""),
                )
                for r in results.get("results", [])
            ]
        except ImportError as exc:
            raise AgentExecutionError(
                "Tavily package not installed. Run: pip install tavily-python"
            ) from exc
        except Exception as exc:
            raise AgentExecutionError(f"Tavily search failed: {exc}") from exc

    def _search_mock(self, query: str, max_results: int) -> list[SourceDocument]:
        """Return mock search results for testing."""
        return [
            SourceDocument(
                title=f"Mock Source {i + 1} for: {query[:30]}",
                url=f"https://example.com/source-{i + 1}",
                snippet=(
                    f"This is a mock search result for the query '{query}'. "
                    "It contains relevant information about the topic."
                ),
            )
            for i in range(min(max_results, 3))
        ]
