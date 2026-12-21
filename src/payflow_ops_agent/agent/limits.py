"""The per-run guardrails: tool calls, tokens, cost, and model calls."""

from dataclasses import dataclass

from payflow_ops_agent.settings import Settings

TOOL_CALL_CEILING = 8


@dataclass(frozen=True)
class Limits:
    max_tool_calls: int = TOOL_CALL_CEILING
    max_total_tokens: int = 200_000
    max_cost_usd: float = 1.0
    max_output_tokens: int = 16_000

    def __post_init__(self) -> None:
        if not 1 <= self.max_tool_calls <= TOOL_CALL_CEILING:
            raise ValueError(f"max_tool_calls must be 1 to {TOOL_CALL_CEILING}")

    @property
    def max_model_calls(self) -> int:
        # One call per tool round at most, plus the answer and its one retry.
        return self.max_tool_calls + 2

    @classmethod
    def from_settings(cls, settings: Settings) -> "Limits":
        return cls(
            max_tool_calls=settings.agent_max_tool_calls,
            max_total_tokens=settings.agent_max_total_tokens,
            max_cost_usd=settings.agent_max_cost_usd,
            max_output_tokens=settings.agent_max_output_tokens,
        )

    def for_trace(self) -> dict[str, float]:
        return {
            "max_tool_calls": self.max_tool_calls,
            "max_model_calls": self.max_model_calls,
            "max_total_tokens": self.max_total_tokens,
            "max_cost_usd": self.max_cost_usd,
        }
