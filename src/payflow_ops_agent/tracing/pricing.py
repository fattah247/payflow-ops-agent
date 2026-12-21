"""Anthropic list prices per million tokens, for cost estimates in traces. One table, dated."""

from dataclasses import dataclass, replace
from datetime import date

from payflow_ops_agent.tracing.events import Usage

PRICES_AS_OF = date(2026, 11, 3)


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float
    # Some models bill a request at a second rate card once its prompt passes a size.
    long_prompt_above: int | None = None
    long_prompt: "Price | None" = None


def _price(input_usd: float, output_usd: float, cache_read_usd: float | None = None) -> Price:
    # Cache writes (5-minute TTL) cost 1.25x input; reads cost 0.1x input unless listed.
    read = input_usd * 0.1 if cache_read_usd is None else cache_read_usd
    return Price(input_usd, output_usd, read, input_usd * 1.25)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": _price(8.00, 40.00, 0.20),
    "claude-fable-5-1": _price(10.00, 50.00, 0.25),
    "claude-fable-5": _price(10.00, 50.00),
    "claude-opus-5-5": _price(4.00, 20.00, 0.20),
    "claude-opus-5": _price(5.00, 25.00),
    "claude-opus-4-8": _price(5.00, 25.00),
    "claude-opus-4-7": _price(5.00, 25.00),
    "claude-opus-4-6": _price(5.00, 25.00),
    "claude-sonnet-5-5": _price(2.00, 10.00, 0.10),
    "claude-sonnet-5": _price(2.00, 10.00),
    "claude-sonnet-4-6": _price(3.00, 15.00),
    "claude-haiku-5-5": replace(
        _price(0.10, 0.50), long_prompt_above=100_000, long_prompt=_price(0.50, 2.50)
    ),
    "claude-haiku-4-5": _price(1.00, 5.00),
}


def estimate_cost(model: str, usage: Usage) -> float | None:
    """US dollars at list price for one model call, or None for a model the table doesn't know."""
    price = PRICES.get(model)
    if price is None:
        return None
    prompt = usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
    if price.long_prompt and price.long_prompt_above and prompt > price.long_prompt_above:
        price = price.long_prompt
    per_token = 1_000_000
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_input_tokens * price.cache_read
        + usage.cache_creation_input_tokens * price.cache_write
    ) / per_token
