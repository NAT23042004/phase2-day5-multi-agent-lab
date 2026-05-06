from multi_agent_research_lab.agents import SupervisorAgent
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState


def test_supervisor_routes_to_researcher() -> None:
    """Test that supervisor routes to researcher when research_notes is empty."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    agent = SupervisorAgent()
    result = agent.run(state)
    assert result.current_route == "researcher"
    assert result.iteration == 1
