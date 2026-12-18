import pytest

from payflow_ops_agent.agent import Limits
from payflow_ops_agent.agent.budget import MIN_OUTPUT_TOKENS, estimate_tokens, output_allowance
from payflow_ops_agent.tracing import Usage
from payflow_ops_agent.tracing.pricing import estimate_cost


def allowance(model: str = "claude-opus-5-5", **kwargs: object) -> tuple[int, str, bool]:
    limits = kwargs.pop("limits", Limits())
    assert isinstance(limits, Limits)
    used = kwargs.pop("used", Usage())
    assert isinstance(used, Usage)
    cost = kwargs.pop("cost", 0.0)
    assert cost is None or isinstance(cost, float)
    prompt = kwargs.pop("prompt", 10_000)
    assert isinstance(prompt, int)
    result = output_allowance(
        model=model, limits=limits, used=used, cost_so_far=cost, prompt_estimate=prompt
    )
    return result.max_tokens, result.limited_by, result.enough


def test_plenty_of_budget_keeps_the_configured_max_tokens() -> None:
    assert allowance() == (16_000, "max_output_tokens", True)


def test_token_budget_caps_output() -> None:
    tokens, reason, enough = allowance(
        limits=Limits(max_total_tokens=30_000), used=Usage(input_tokens=12_000)
    )
    assert tokens == 30_000 - 12_000 - 10_000
    assert reason.startswith("token budget (12000 used, next prompt about 10000")
    assert enough


def test_cost_budget_caps_output_at_the_worst_case() -> None:
    tokens, reason, _ = allowance(limits=Limits(max_cost_usd=0.2), cost=0.05)
    worst = estimate_cost(
        "claude-opus-5-5", Usage(cache_creation_input_tokens=10_000, output_tokens=tokens)
    )
    one_more = estimate_cost(
        "claude-opus-5-5", Usage(cache_creation_input_tokens=10_000, output_tokens=tokens + 1)
    )
    assert worst is not None
    assert one_more is not None
    assert 0.05 + worst <= 0.2 < 0.05 + one_more
    assert reason.startswith("cost budget ($0.0500 spent of $0.2)")


def test_long_prompt_rate_card_is_used_for_the_worst_case() -> None:
    short, _, _ = allowance("claude-haiku-5-5", limits=Limits(max_cost_usd=0.02), prompt=90_000)
    long, _, _ = allowance("claude-haiku-5-5", limits=Limits(max_cost_usd=0.1), prompt=110_000)
    assert short == 16_000
    assert long < 16_000


def test_unknown_price_leaves_only_the_token_budget() -> None:
    assert allowance("unlisted", limits=Limits(max_cost_usd=0.000001)) == (
        16_000,
        "max_output_tokens",
        True,
    )
    assert allowance(cost=None)[0] == 16_000


def test_too_little_left_is_not_enough() -> None:
    tokens, _, enough = allowance(limits=Limits(max_total_tokens=10_500))
    assert tokens == 500
    assert tokens < MIN_OUTPUT_TOKENS
    assert not enough


@pytest.mark.parametrize(("chars", "tokens"), [(0, 0), (1, 1), (2, 1), (3, 2), (10_000, 5_000)])
def test_estimate_errs_high(chars: int, tokens: int) -> None:
    assert estimate_tokens(chars) == tokens
