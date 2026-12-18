"""When a PayFlow call may be sent again, and how long to wait first."""

import random
from dataclasses import dataclass, field

import httpx

# Only methods HTTP defines as idempotent are retried. A POST is never resent here: a second
# send could duplicate a side effect, so its caller decides, with the same Idempotency-Key.
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay: float = 0.2
    max_delay: float = 5.0
    rng: random.Random = field(default_factory=random.Random, compare=False)

    def delay(self, retry_number: int, retry_after: float | None = None) -> float:
        """Exponential backoff with full jitter; a server's Retry-After wins, capped."""
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay)
        ceiling = min(self.max_delay, self.base_delay * (2**retry_number))
        return self.rng.uniform(0, ceiling)


def may_retry(method: str) -> bool:
    return method.upper() in IDEMPOTENT_METHODS


def should_retry_status(status: int, body_retryable: bool | None) -> bool:
    if status not in RETRYABLE_STATUSES:
        return False
    # PayFlow marks each error retryable or not; an explicit "no" is respected.
    return body_retryable is not False


def retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None  # An HTTP date: fall back to backoff.
