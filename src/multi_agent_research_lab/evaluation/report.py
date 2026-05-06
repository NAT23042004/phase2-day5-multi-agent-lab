"""Benchmark report rendering."""

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render benchmark metrics to markdown."""

    lines = [
        "# Benchmark Report",
        "",
        "## Summary",
        "",
    ]

    if metrics:
        avg_latency = sum(m.latency_seconds for m in metrics) / len(metrics)
        avg_quality = (
            sum(m.quality_score for m in metrics if m.quality_score is not None) / len(metrics)
            if any(m.quality_score is not None for m in metrics)
            else 0
        )
        lines.append(f"- **Runs**: {len(metrics)}")
        lines.append(f"- **Avg Latency**: {avg_latency:.2f}s")
        lines.append(f"- **Avg Quality**: {avg_quality:.1f}/10")
        lines.append("")

    lines.extend([
        "## Detailed Results",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality | Citation % | Failure | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])

    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        citation = "" if item.citation_coverage is None else f"{item.citation_coverage:.0%}"
        failure = "" if item.failure_rate is None else f"{item.failure_rate:.0%}"
        row = f"| {item.run_name} | {item.latency_seconds:.2f} |"
        row += f" {cost} | {quality} | {citation} | {failure} | {item.notes} |"
        lines.append(row)

    lines.extend([
        "",
        "## Analysis",
        "",
    ])

    low_cost = any(
        m.estimated_cost_usd and m.estimated_cost_usd < 0.01 for m in metrics
    )
    lines.append(f"- Cost efficiency: {'Low' if low_cost else 'Moderate'}")

    high_quality = any(
        m.quality_score and m.quality_score >= 7 for m in metrics
    )
    lines.append(f"- Quality threshold: {'Met' if high_quality else 'Below target'}")

    lines.extend([
        "",
        "Trace logs: `reports/traces/`",
    ])

    return "\n".join(lines) + "\n"
