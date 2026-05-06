"""Run benchmarks comparing baseline vs multi-agent approaches.

Usage:
    uv run python scripts/run_benchmark.py [--query "Your query"] [--provider openai|local]

Loads configuration from .env via the project's Settings class.
"""

import argparse
import os

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import AgentName, AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.services.llm_client import LLMClient, LLMProvider


def baseline_runner(
    query: str,
    provider: str = "openai",
    model: str | None = None,
) -> ResearchState:
    """Run baseline LLM directly."""
    settings = get_settings()
    if model is None:
        model = settings.openai_model if provider == "openai" else "local-model"

    state = ResearchState(request=ResearchQuery(query=query))
    base_url = os.getenv("BASE_URL") if provider == "local" else None
    llm = LLMClient(
        model=model,
        temperature=0.2,
        provider=LLMProvider(provider),
        base_url=base_url,
    )
    response = llm.complete(
        system_prompt="You are a research assistant. Answer the query clearly and concisely.",
        user_prompt=query,
    )
    state.final_answer = response.content
    state.agent_results.append(
        AgentResult(
            agent=AgentName.BASELINE,
            content=response.content,
            metadata={
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            },
        )
    )
    return state


def multi_agent_runner(
    query: str,
    provider: str = "openai",
    model: str | None = None,
) -> ResearchState:
    """Run multi-agent workflow."""
    settings = get_settings()
    if model is None:
        model = settings.openai_model if provider == "openai" else "local-model"

    state = ResearchState(request=ResearchQuery(query=query))
    base_url = os.getenv("BASE_URL") if provider == "local" else None
    workflow = MultiAgentWorkflow(
        provider=provider,
        base_url=base_url,
    )
    return workflow.run(state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark comparison")
    parser.add_argument(
        "--query",
        default="What is Retrieval-Augmented Generation (RAG)?",
        help="Research query",
    )
    parser.add_argument(
        "--provider",
        default="openai",
        choices=["openai", "local"],
        help="LLM provider",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: from OPENAI_MODEL env var)",
    )
    args = parser.parse_args()

    print(f"Running benchmarks with provider={args.provider}, model={args.model or 'from env'}")
    print(f"Query: {args.query}\n")

    print("Running baseline benchmark...")

    def baseline_runner_wrapper(query: str) -> ResearchState:
        return baseline_runner(query, args.provider, args.model)

    _, baseline_metrics = run_benchmark("baseline", args.query, baseline_runner_wrapper)

    print("Running multi-agent benchmark...")

    def multi_runner_wrapper(query: str) -> ResearchState:
        return multi_agent_runner(query, args.provider, args.model)

    _, multi_metrics = run_benchmark("multi-agent", args.query, multi_runner_wrapper)

    # Generate report
    report = render_markdown_report([baseline_metrics, multi_metrics])

    # Save to file
    with open("reports/benchmark_report.md", "w") as f:
        f.write(report)

    print("\nBenchmark report saved to reports/benchmark_report.md")
    print("\n" + report)


if __name__ == "__main__":
    main()
