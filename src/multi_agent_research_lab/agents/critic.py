"""Optional critic agent for fact-checking and validation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState


class CriticAgent(BaseAgent):
    """Optional fact-checking and safety-review agent."""

    name = "critic"

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings."""

        findings = []

        if not state.final_answer:
            findings.append("No final answer produced")
        else:
            if len(state.final_answer) < 50:
                findings.append("Answer suspiciously short")
            if not state.sources:
                findings.append("No sources collected")
            else:
                cited = self._check_citation_coverage(state)
                if cited < 0.5:
                    findings.append(f"Low citation coverage: {cited:.0%}")

        state.critic_notes = "; ".join(findings) if findings else "Passed"
        return state

    def _check_citation_coverage(self, state: ResearchState) -> float:
        """Check what fraction of sources are cited in the answer."""
        if not state.sources or not state.final_answer:
            return 0.0
        answer_lower = state.final_answer.lower()
        cited = sum(
            1 for s in state.sources if s.title.lower() in answer_lower
        )
        return cited / len(state.sources)
