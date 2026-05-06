"""Supervisor / router implementation."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import traceable


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    @traceable("supervisor_run")
    def run(self, state: ResearchState) -> ResearchState:
        """Update `state.route_history` with the next route."""
        if state.iteration >= state.max_iterations:
            state.record_route("done")
            return state

        route = self._decide_route(state)
        state.record_route(route)
        return state

    def _decide_route(self, state: ResearchState) -> str:
        """Decide next agent based on state completeness."""
        if not state.research_notes:
            return "researcher"
        if not state.analysis_notes:
            return "analyst"
        if not state.final_answer:
            return "writer"
        return "done"
