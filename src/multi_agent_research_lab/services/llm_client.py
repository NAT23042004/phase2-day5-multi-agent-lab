"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.
Supports both OpenAI API and local models (Ollama, LM Studio, etc.).
"""

from dataclasses import dataclass
from enum import StrEnum

import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.observability.tracing import trace_span


class LLMProvider(StrEnum):
    """Supported LLM providers."""

    OPENAI = "openai"
    LOCAL = "local"


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """Provider-agnostic LLM client with retry logic.

    Supports:
    - OpenAI API (requires OPENAI_API_KEY)
    - Local models via OpenAI-compatible endpoints (Ollama, LM Studio, etc.)
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        provider: LLMProvider = LLMProvider.OPENAI,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model
        self.temperature = temperature
        self.provider = provider

        if provider == LLMProvider.OPENAI:
            self.client = openai.OpenAI(api_key=settings.openai_api_key)
        elif provider == LLMProvider.LOCAL:
            # Local models use OpenAI-compatible API (Ollama: http://localhost:11434/v1)
            self.client = openai.OpenAI(api_key="not-needed", base_url=base_url or "http://localhost:11434/v1")
        else:
            raise AgentExecutionError(f"Unknown provider: {provider}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion with retry logic."""
        with trace_span("llm_complete", {"model": self.model}):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content or ""
                input_tokens = response.usage.prompt_tokens if response.usage else None
                output_tokens = response.usage.completion_tokens if response.usage else None
                cost_usd = self._estimate_cost(input_tokens, output_tokens)
                return LLMResponse(
                    content=content,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                )
            except openai.OpenAIError as exc:
                raise AgentExecutionError(f"LLM call failed: {exc}") from exc

    def _estimate_cost(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        """Estimate cost (only for OpenAI API calls)."""
        if self.provider != LLMProvider.OPENAI:
            return None
        if input_tokens is None or output_tokens is None:
            return None
        return (input_tokens * 0.000005) + (output_tokens * 0.000015)
