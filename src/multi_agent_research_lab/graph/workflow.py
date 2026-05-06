"""LangGraph workflow implementation."""

from typing import Any

from langgraph.graph import END, StateGraph

from multi_agent_research_lab.agents import (
    AnalystAgent,
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import (
    configure_langsmith,
    get_langfuse_callbacks,
)


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph."""

    def __init__(
        self,
        provider: str = "openai",
        base_url: str | None = None,
    ) -> None:
        self.supervisor = SupervisorAgent()
        self.researcher = ResearcherAgent(provider=provider, base_url=base_url)
        self.analyst = AnalystAgent(provider=provider, base_url=base_url)
        self.writer = WriterAgent(provider=provider, base_url=base_url)
        self._graph: Any = None

    def build(self) -> Any:
        """Create and compile the LangGraph graph."""
        graph = StateGraph(ResearchState)

        graph.add_node("supervisor", self._supervisor_node)
        graph.add_node("researcher", self._researcher_node)
        graph.add_node("analyst", self._analyst_node)
        graph.add_node("writer", self._writer_node)

        graph.set_entry_point("supervisor")

        graph.add_conditional_edges(
            "supervisor",
            self._route_decision,
            {"researcher": "researcher", "analyst": "analyst", "writer": "writer", "done": END},
        )

        graph.add_edge("researcher", "supervisor")
        graph.add_edge("analyst", "supervisor")
        graph.add_edge("writer", END)

        self._graph = graph.compile()
        return self._graph

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state."""
        configure_langsmith()

        if self._graph is None:
            self.build()

        callbacks = get_langfuse_callbacks()
        config = {"callbacks": callbacks} if callbacks else {}

        result = self._graph.invoke(state, config)
        if isinstance(result, dict):
            return ResearchState(**result)
        return result  # type: ignore[no-any-return]

    def _supervisor_node(self, state: ResearchState) -> ResearchState:
        return self.supervisor.run(state)

    def _researcher_node(self, state: ResearchState) -> ResearchState:
        return self.researcher.run(state)

    def _analyst_node(self, state: ResearchState) -> ResearchState:
        return self.analyst.run(state)

    def _writer_node(self, state: ResearchState) -> ResearchState:
        return self.writer.run(state)

    def _route_decision(self, state: ResearchState) -> str:
        if state.current_route:
            return state.current_route
        return "done"
