"""Writer agent implementation."""

from typing import Any

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import traceable
from multi_agent_research_lab.services.llm_client import LLMClient, LLMProvider


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(
        self,
        provider: str = "openai",
        base_url: str | None = None,
    ) -> None:
        self.llm = LLMClient(
            model="gpt-4o-mini" if provider == "openai" else "local-model",
            temperature=0.4,
            provider=LLMProvider(provider),
            base_url=base_url,
        )

    @traceable("writer_run")
    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.final_answer`."""
        citations = self._format_citations([s.model_dump() for s in state.sources])
        answer = self.llm.complete(
            system_prompt="You are a writer. Synthesize a clear answer with citations.",
            user_prompt=self._build_prompt(
                state.research_notes or "", state.analysis_notes or "", citations
            ),
        )
        state.final_answer = answer.content
        state.agent_results.append(
            AgentResult(
                agent=AgentName.WRITER,
                content=answer.content,
                metadata={
                    "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens,
                },
            )
        )
        return state

    def _build_prompt(self, research: str, analysis: str, citations: str) -> str:
        result = f"Research:\n{research}\n\nAnalysis:\n{analysis}"
        result += f"\n\nCitations:\n{citations}\n\nWrite answer."
        return result

    def _format_citations(self, sources: list[dict[str, Any]]) -> str:
        if not sources:
            return "No sources"
        return "\n".join(f"- {s.get('title', '')}: {s.get('url', '')}" for s in sources)
