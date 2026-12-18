import random

import pytest

from payflow_ops_agent.payflow_client.retry import RetryPolicy, may_retry, should_retry_status


def test_backoff_grows_exponentially_with_full_jitter() -> None:
    policy = RetryPolicy(base_delay=0.5, max_delay=100.0, rng=random.Random(1))
    for retry_number in range(5):
        ceiling = 0.5 * 2**retry_number
        delays = [policy.delay(retry_number) for _ in range(200)]
        assert all(0 <= d <= ceiling for d in delays)
        assert max(delays) > ceiling * 0.8, "jitter spreads over the whole window"


def test_backoff_is_capped() -> None:
    policy = RetryPolicy(base_delay=1.0, max_delay=3.0, rng=random.Random(1))
    assert all(policy.delay(20) <= 3.0 for _ in range(100))


def test_retry_after_is_used_but_capped() -> None:
    policy = RetryPolicy(max_delay=5.0)
    assert policy.delay(0, retry_after=2.0) == 2.0
    assert policy.delay(0, retry_after=60.0) == 5.0


@pytest.mark.parametrize(("method", "expected"), [("GET", True), ("get", True), ("POST", False)])
def test_only_idempotent_methods_retry(method: str, expected: bool) -> None:
    assert may_retry(method) is expected


@pytest.mark.parametrize(
    ("status", "retryable", "expected"),
    [
        (503, None, True),
        (503, True, True),
        (503, False, False),
        (429, None, True),
        (409, True, False),
        (404, None, False),
    ],
)
def test_retryable_statuses(status: int, retryable: bool | None, expected: bool) -> None:
    assert should_retry_status(status, retryable) is expected
