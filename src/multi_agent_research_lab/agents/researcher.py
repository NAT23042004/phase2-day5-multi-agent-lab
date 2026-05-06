"""Researcher agent implementation."""

from typing import Any

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import traceable
from multi_agent_research_lab.services.llm_client import LLMClient, LLMProvider
from multi_agent_research_lab.services.search_client import SearchClient


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(
        self,
        provider: str = "openai",
        base_url: str | None = None,
    ) -> None:
        self.search = SearchClient()
        self.llm = LLMClient(
            model="gpt-4o-mini" if provider == "openai" else "local-model",
            temperature=0.2,
            provider=LLMProvider(provider),
            base_url=base_url,
        )

    @traceable("researcher_run")
    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""
        sources = self.search.search(state.request.query, state.request.max_sources)
        state.sources = sources

        notes = self.llm.complete(
            system_prompt="You are a research assistant. Summarize sources into notes.",
            user_prompt=self._build_prompt(state.request.query, [s.model_dump() for s in sources]),
        )
        state.research_notes = notes.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.RESEARCHER,
                content=notes.content,
                metadata={
                    "input_tokens": notes.input_tokens,
                    "output_tokens": notes.output_tokens,
                },
            )
        )
        return state

    def _build_prompt(self, query: str, sources: list[dict[str, Any]]) -> str:
        source_text = "\n".join(f"- {s.get('title', '')}: {s.get('snippet', '')}" for s in sources)
        return f"Query: {query}\n\nSources:\n{source_text}\n\nProvide research notes."
