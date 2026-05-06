"""Benchmark for single-agent vs multi-agent."""

from collections.abc import Callable
from time import perf_counter

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState

Runner = Callable[[str], ResearchState]


def run_benchmark(
    run_name: str, query: str, runner: Runner
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Measure latency, token usage, cost, and quality."""
    started = perf_counter()
    state = runner(query)
    latency = perf_counter() - started

    input_tokens = sum(r.metadata.get("input_tokens", 0) for r in state.agent_results)
    output_tokens = sum(r.metadata.get("output_tokens", 0) for r in state.agent_results)
    cost = _estimate_cost(input_tokens, output_tokens)
    quality = _score_quality(state)
    citation_cov = _calc_citation_coverage(state)
    failure = _calc_failure_rate(state)

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=cost,
        quality_score=quality,
        citation_coverage=citation_cov,
        failure_rate=failure,
        notes=f"Tokens: {input_tokens}+{output_tokens}",
    )
    return state, metrics


def _estimate_cost(input_tokens: int, output_tokens: int) -> float | None:
    """Estimate cost at gpt-4o-mini rates."""
    if not input_tokens and not output_tokens:
        return None
    return (input_tokens * 0.000005) + (output_tokens * 0.000015)


def _score_quality(state: ResearchState) -> float | None:
    """Score quality on a 0-10 rubric."""
    if not state.final_answer:
        return None

    score = 0.0

    # Has a final answer
    score += 2.0

    # Answer length is reasonable (100-2000 chars)
    length = len(state.final_answer)
    if 100 <= length <= 2000:
        score += 3.0
    elif length > 2000:
        score += 2.0

    # Has research notes
    if state.research_notes:
        score += 2.0

    # Has analysis
    if state.analysis_notes:
        score += 1.5

    # Has sources and citations
    if state.sources:
        score += 1.5

    return min(score, 10.0)


def _calc_citation_coverage(state: ResearchState) -> float | None:
    """Calculate fraction of sources cited in final answer."""
    if not state.sources or not state.final_answer:
        return None
    answer_lower = state.final_answer.lower()
    cited = sum(1 for s in state.sources if s.title.lower() in answer_lower)
    return cited / len(state.sources)


def _calc_failure_rate(state: ResearchState) -> float | None:
    """Calculate failure rate (0.0 if successful, 1.0 if failed)."""
    if state.errors or not state.final_answer:
        return 1.0
    return 0.0
