# Multi-Agent Research Lab

A production-grade multi-agent research system built with LangGraph. Implements a supervisor-controlled workflow where specialized agents (Researcher → Analyst → Writer) collaborate to produce cited research outputs, benchmarked against a single-agent baseline.

## Quick Start (From Scratch)

### Prerequisites

- Python >= 3.11
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- OpenAI API key (for OpenAI provider)
- OR a local LLM endpoint (Ollama, LM Studio, etc.)

### 1. Clone & Install

```bash
git clone https://github.com/NAT23042004/phase2-day5-multi-agent-lab.git
cd phase2-day5-multi-agent-lab

# Install project with all dependencies (dev + llm extras)
uv sync --all-extras
```

### 2. Configure Environment

```bash
# Copy example env (if .env.example exists) or create .env directly
cp .env.example .env  # (optional)

# Edit .env and add your API keys
nano .env  # or use your editor
```

Required `.env` variables:

```bash
# Required for OpenAI provider
OPENAI_API_KEY=sk-proj-...

# Required for web search in Researcher agent
TAVILY_API_KEY=tvly-...

# Optional: LangSmith tracing (auto-traces LLM calls + agent spans)
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=multi-agent-research-lab

# Optional: Langfuse tracing (needs: uv add langfuse)
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Verify Installation

```bash
# Run lint, typecheck, and tests
make lint        # Ruff linting (should pass)
make typecheck   # MyPy type checking (should pass)
make test        # Pytest (4 tests should pass)
```

### 4. Run the System

**Single-Agent Baseline:**
```bash
uv run python -m multi_agent_research_lab.cli baseline \
  --query "What is Retrieval-Augmented Generation (RAG)?" \
  --provider openai
```

**Multi-Agent Workflow:**
```bash
uv run python -m multi_agent_research_lab.cli multi-agent \
  --query "What is Retrieval-Augmented Generation (RAG)?" \
  --provider openai
```

**With Local LLM (e.g., Ollama):**
```bash
uv run python -m multi_agent_research_lab.cli multi-agent \
  --query "Your question here" \
  --provider local \
  --base-url "http://localhost:11434/v1"
```

### 5. Run Benchmark

```bash
# Generate benchmark report comparing baseline vs multi-agent
uv run python scripts/run_benchmark.py
```

This runs both baseline and multi-agent approaches, then generates `reports/benchmark_report.md` with latency, cost, quality, and citation coverage metrics.

To customize the query, edit `scripts/run_benchmark.py` and modify the `query` variable.

---

## Tracing Setup

### LangSmith Tracing (Recommended)

LangSmith tracing works **automatically** when these env vars are set in `.env`:

```bash
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=multi-agent-research-lab
```

**What gets traced:**
- Graph execution (supervisor → researcher → analyst → writer)
- Each LLM API call (with model name, tokens, latency)
- Per-agent spans (`supervisor_run`, `researcher_run`, `analyst_run`, `writer_run`)

**View traces:**
1. Go to https://smith.langchain.com/
2. Select project: `multi-agent-research-lab`
3. Run: `uv run python -m multi_agent_research_lab.cli multi-agent --query "test"`

### Langfuse Tracing (Optional)

1. Install: `uv add langfuse` (or `uv sync --all-extras`)
2. Add to `.env`:
   ```bash
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```
3. Traces appear at: https://cloud.langfuse.com/

### Verifying Tracing Works

Run the multi-agent workflow and check logs:
```bash
uv run python -m multi_agent_research_lab.cli multi-agent --query "What is RAG?"
# Should see: "LangSmith tracing configured for project: multi-agent-research-lab"
```

### 3. Verify Installation

```bash
# Run lint, typecheck, and tests
make lint        # Ruff linting (should pass)
make typecheck   # MyPy type checking (should pass)
make test        # Pytest (4 tests should pass)
```

### 4. Run the System

**Single-Agent Baseline:**
```bash
uv run python -m multi_agent_research_lab.cli baseline \
  --query "What is Retrieval-Augmented Generation (RAG)?" \
  --provider openai
```

**Multi-Agent Workflow:**
```bash
uv run python -m multi_agent_research_lab.cli multi-agent \
  --query "What is Retrieval-Augmented Generation (RAG)?" \
  --provider openai
```

**With Local LLM (e.g., Ollama):**
```bash
uv run python -m multi_agent_research_lab.cli multi-agent \
  --query "Your question here" \
  --provider local \
  --base-url "http://localhost:11434/v1"
```

### 5. Run Benchmark

```bash
# Generate benchmark report comparing baseline vs multi-agent
uv run python scripts/run_benchmark.py
```

This runs both baseline and multi-agent approaches, then generates `reports/benchmark_report.md` with latency, cost, quality, and citation coverage metrics.

To customize the query, edit `scripts/run_benchmark.py` and modify the `query` variable.

---

## Project Structure

```
.
├── src/multi_agent_research_lab/
│   ├── agents/              # Agent implementations
│   │   ├── base.py          # Abstract BaseAgent class
│   │   ├── supervisor.py    # Routes to next agent
│   │   ├── researcher.py    # Searches web, creates research notes
│   │   ├── analyst.py       # Analyzes research, extracts insights
│   │   ├── writer.py        # Synthesizes final answer with citations
│   │   └── critic.py        # (Optional) Reviews outputs
│   ├── core/                # Shared utilities
│   │   ├── config.py        # Pydantic Settings
│   │   ├── state.py         # ResearchState (shared state)
│   │   ├── schemas.py       # Pydantic models (AgentResult, SourceDocument, etc.)
│   │   └── errors.py        # Custom exceptions
│   ├── graph/               # LangGraph workflow
│   │   └── workflow.py      # MultiAgentWorkflow builder
│   ├── services/            # External service clients
│   │   ├── llm_client.py    # OpenAI/Local LLM client
│   │   └── search_client.py # Tavily web search
│   ├── evaluation/          # Benchmarking
│   │   ├── benchmark.py     # run_benchmark(), metrics calculation
│   │   └── report.py        # Markdown report rendering
│   ├── observability/       # Tracing
│   │   ├── logging.py       # Logging config
│   │   └── tracing.py       # LangSmith/Langfuse integration
│   └── cli.py              # Typer CLI entrypoint
├── tests/                   # Unit tests
├── reports/                 # Benchmark outputs
│   └── benchmark_report.md
├── notebooks/               # Jupyter demo
│   └── demo.ipynb
├── Makefile                 # Common commands (lint, test, typecheck)
├── pyproject.toml          # Project config + dependencies
└── .env                    # Your API keys (gitignored)
```

---

## Architecture

```
User Query
    |
    v
Supervisor (routes based on state completeness)
    |
    ├──→ Researcher Agent  → populates state.sources + state.research_notes
    ├──→ Analyst Agent     → populates state.analysis_notes
    └──→ Writer Agent      → populates state.final_answer (with citations)
    |
    v
Benchmark Report (latency, cost, quality, citation coverage)
```

**Flow:** Supervisor checks state → routes to next agent → agent updates state → loops until `state.final_answer` is set or `max_iterations` reached.

---

## Development Workflow

### Make Commands

```bash
make lint          # Run Ruff linter
make format        # Auto-format code with Ruff
make typecheck     # Run MyPy type checking
make test          # Run Pytest suite
make install       # Sync dependencies (uv sync --all-extras)
make run-baseline  # Quick baseline run with default query
make run-multi     # Quick multi-agent run with default query
make clean         # Remove cache directories
```

### Adding a New Agent

1. Create `src/multi_agent_research_lab/agents/your_agent.py`:

```python
from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState

class YourAgent(BaseAgent):
    name = "your_agent"

    def run(self, state: ResearchState) -> ResearchState:
        # Your logic here
        return state
```

2. Register in `src/multi_agent_research_lab/agents/__init__.py`
3. Add node + edge in `src/multi_agent_research_lab/graph/workflow.py`
4. Update supervisor routing in `supervisor.py`

---

## Configuration

Edit `src/multi_agent_research_lab/core/config.py` or `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | - | Your OpenAI API key |
| `TAVILY_API_KEY` | - | Tavily search API key |
| `LOG_LEVEL` | `INFO` | Logging level |
| `MAX_ITERATIONS` | `6` | Max supervisor loops |
| `TIMEOUT_SECONDS` | `60` | Workflow timeout |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'pydantic'`**
→ Run `uv sync --all-extras` to install all dependencies.

**`ModuleNotFoundError: No module named 'tavily'`**
→ Ensure `tavily-python` is in `pyproject.toml` under `[project.optional-dependencies] ll m`, then re-run `uv sync --all-extras`.

**`AttributeError: 'dict' object has no attribute 'model_dump_json'`**
→ Fixed in `workflow.py` — ensures `ResearchState` object is returned, not raw dict.

**Tests fail with import errors**
→ Ensure you run via `uv run pytest` or activate the virtual environment first.

**Slow dependency installation**
→ `uv` is significantly faster than `pip`. Ensure you're using `uv sync` not `pip install`.

---

## Contributing

1. Create a branch: `git checkout -b your-feature`
2. Make small, clear commits
3. Ensure `.env` is NOT committed (already in `.gitignore`)
4. Run `make lint`, `make typecheck`, `make test` before submitting
5. Write benchmark report to `reports/benchmark_report.md`

See `CONTRIBUTING.md` for detailed guidelines.

---

## References

- [Building Effective Agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents)
- [LangGraph Concepts](https://langchain-ai.github.io/langgraph/concepts/)
- [LangSmith Tracing](https://docs.smith.langchain.com/)
- [Langfuse Tracing](https://langfuse.com/docs)
