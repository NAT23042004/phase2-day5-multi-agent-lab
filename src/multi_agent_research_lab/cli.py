"""Command-line entrypoint for the lab starter."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.services.llm_client import LLMClient, LLMProvider

app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    provider: Annotated[
        str, typer.Option("--provider", help="LLM provider: openai or local")
    ] = "openai",
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Base URL for local models")
    ] = None,
) -> None:
    """Run a single-agent baseline using LLM directly."""

    _init()

    request = ResearchQuery(query=query)
    state = ResearchState(request=request)

    llm = LLMClient(
        model="gpt-4o-mini" if provider == "openai" else "local-model",
        temperature=0.2,
        provider=LLMProvider(provider),
        base_url=base_url,
    )
    response = llm.complete(
        system_prompt="You are a research assistant. Answer the query clearly and concisely.",
        user_prompt=query,
    )
    state.final_answer = response.content
    meta = {"input_tokens": response.input_tokens, "output_tokens": response.output_tokens}
    state.agent_results.append(
        AgentResult(agent=AgentName.BASELINE, content=response.content, metadata=meta)
    )
    console.print(Panel.fit(state.final_answer, title="Single-Agent Baseline"))
    msg = f"Tokens: {response.input_tokens}+{response.output_tokens}"
    msg += f", Cost: ${response.cost_usd or 0:.4f}"
    console.print(f"[dim]{msg}[/dim]")


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    provider: Annotated[
        str, typer.Option("--provider", help="LLM provider: openai or local")
    ] = "openai",
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Base URL for local models")
    ] = None,
) -> None:
    """Run the multi-agent workflow skeleton."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow(provider=provider, base_url=base_url)
    try:
        result = workflow.run(state)
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc
    console.print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
