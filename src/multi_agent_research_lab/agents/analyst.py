"""Analyst agent implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import traceable
from multi_agent_research_lab.services.llm_client import LLMClient, LLMProvider


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(
        self,
        provider: str = "openai",
        base_url: str | None = None,
    ) -> None:
        self.llm = LLMClient(
            model="gpt-4o-mini" if provider == "openai" else "local-model",
            temperature=0.1,
            provider=LLMProvider(provider),
            base_url=base_url,
        )

    @traceable("analyst_run")
    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.analysis_notes`."""
        source_titles = [s.title for s in state.sources] if state.sources else []
        analysis = self.llm.complete(
            system_prompt="You are an analyst. Extract key claims, compare viewpoints.",
            user_prompt=self._build_prompt(state.research_notes or "", source_titles),
        )
        state.analysis_notes = analysis.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.ANALYST,
                content=analysis.content,
                metadata={
                    "input_tokens": analysis.input_tokens,
                    "output_tokens": analysis.output_tokens,
                },
            )
        )
        return state

    def _build_prompt(self, research_notes: str, source_titles: list[str]) -> str:
        sources = "\n".join(f"- {t}" for t in source_titles) if source_titles else "No sources"
        return f"Research Notes:\n{research_notes}\n\nSources:\n{sources}\n\nProvide analysis."
