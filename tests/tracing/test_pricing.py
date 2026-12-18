import pytest

from payflow_ops_agent.tracing.events import Usage
from payflow_ops_agent.tracing.pricing import PRICES, estimate_cost


def test_cost_adds_input_output_and_cache_tokens() -> None:
    price = PRICES["claude-opus-5-5"]
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    expected = price.input + price.output + price.cache_read + price.cache_write
    assert estimate_cost("claude-opus-5-5", usage) == pytest.approx(expected)


def test_small_run_cost() -> None:
    usage = Usage(input_tokens=10_000, output_tokens=1_000)
    assert estimate_cost("claude-sonnet-5-5", usage) == pytest.approx(0.03)


def test_unknown_model_has_no_cost() -> None:
    assert estimate_cost("some-future-model", Usage(input_tokens=5)) is None


def test_cache_prices_follow_the_rules() -> None:
    for price in PRICES.values():
        assert price.cache_write == pytest.approx(price.input * 1.25)
        assert price.cache_read < price.input


def test_fable_5_1_cache_reads() -> None:
    assert PRICES["claude-fable-5-1"].cache_read == 0.25


def test_haiku_5_5_bills_long_prompts_at_the_higher_rate() -> None:
    short = Usage(input_tokens=100_000, output_tokens=1_000)
    long = Usage(input_tokens=60_000, cache_read_input_tokens=40_001, output_tokens=1_000)
    assert estimate_cost("claude-haiku-5-5", short) == pytest.approx(
        (100_000 * 0.10 + 1_000 * 0.50) / 1_000_000
    )
    assert estimate_cost("claude-haiku-5-5", long) == pytest.approx(
        (60_000 * 0.50 + 40_001 * 0.05 + 1_000 * 2.50) / 1_000_000
    )
