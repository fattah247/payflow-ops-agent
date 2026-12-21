"""Before each model call: how much output the run's token and cost budgets still allow.

The call's max_tokens is lowered so that even its worst case (every output token used, the whole
prompt billed as a cache write) stays inside both budgets; a run never ends over budget.
"""

import math
from dataclasses import dataclass

from payflow_ops_agent.agent.limits import Limits
from payflow_ops_agent.tracing import Usage
from payflow_ops_agent.tracing.pricing import estimate_cost

# The first prompt, estimated whole: the recorded runs' first prompts were 84-85% of this.
CHARS_PER_TOKEN = 2
# Text added since the last call (tool results, feedback), and the framing of a new turn. The
# recorded runs used up to 0.588 tokens per added character (1.7 characters a token) plus a
# fixed cost per turn; with these, none of their 74 later calls was underestimated.
NEW_CHARS_PER_TOKEN = 1.5
NEW_TURN_TOKENS = 100
MIN_OUTPUT_TOKENS = 1024


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def estimate_new_tokens(chars: int) -> int:
    """Tokens that text added since the last measured call brings to the next prompt."""
    return math.ceil(chars / NEW_CHARS_PER_TOKEN) + NEW_TURN_TOKENS


def total_tokens(usage: Usage) -> int:
    return (
        usage.input_tokens
        + usage.output_tokens
        + usage.cache_read_input_tokens
        + usage.cache_creation_input_tokens
    )


@dataclass(frozen=True)
class Allowance:
    max_tokens: int
    limited_by: str

    @property
    def enough(self) -> bool:
        return self.max_tokens >= MIN_OUTPUT_TOKENS


def output_allowance(
    *, model: str, limits: Limits, used: Usage, cost_so_far: float | None, prompt_estimate: int
) -> Allowance:
    tokens_used = total_tokens(used)
    allowance = Allowance(limits.max_output_tokens, "max_output_tokens")
    by_tokens = limits.max_total_tokens - tokens_used - prompt_estimate
    if by_tokens < allowance.max_tokens:
        allowance = Allowance(
            by_tokens,
            f"token budget ({tokens_used} used, next prompt about {prompt_estimate},"
            f" budget {limits.max_total_tokens})",
        )
    by_cost = _output_tokens_by_cost(model, limits, cost_so_far, prompt_estimate)
    if by_cost is not None and by_cost < allowance.max_tokens:
        spent = cost_so_far or 0.0
        allowance = Allowance(
            by_cost, f"cost budget (${spent:.4f} spent of ${limits.max_cost_usd})"
        )
    return allowance


def _output_tokens_by_cost(
    model: str, limits: Limits, cost_so_far: float | None, prompt_estimate: int
) -> int | None:
    """None when the cost can't be estimated (a model missing from the price table)."""
    prompt = Usage(cache_creation_input_tokens=prompt_estimate)
    prompt_cost = estimate_cost(model, prompt)
    if prompt_cost is None or cost_so_far is None:
        return None
    million_out = estimate_cost(
        model, Usage(cache_creation_input_tokens=prompt_estimate, output_tokens=1_000_000)
    )
    assert million_out is not None
    per_output_token = (million_out - prompt_cost) / 1_000_000
    left = limits.max_cost_usd - cost_so_far - prompt_cost
    return math.floor(left / per_output_token)
