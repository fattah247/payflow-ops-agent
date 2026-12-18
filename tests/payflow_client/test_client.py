import json
import random

import httpx
import pytest
from pydantic import SecretStr

from payflow_ops_agent.payflow_client import (
    PayFlowAuthError,
    PayFlowClient,
    PayFlowClientError,
    PayFlowConnectionError,
    PayFlowNotFoundError,
    PayFlowProtocolError,
    PayFlowServerError,
    PayFlowTimeoutError,
    RetryPolicy,
    api_path,
)
from payflow_ops_agent.settings import Settings


class Recorder:
    """A MockTransport that answers from a script and remembers every request."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def error_body(status: int, code: str, *, retryable: bool = False) -> dict[str, object]:
    return {
        "timestamp": "2026-12-18T09:00:00Z",
        "status": status,
        "error": "Error",
        "code": code,
        "message": f"{code} happened",
        "retryable": retryable,
        "requestId": "payflow-req-1",
    }


def make_client(recorder: Recorder, sleeps: list[float], max_retries: int = 3) -> PayFlowClient:
    return PayFlowClient(
        "http://payflow.test",
        SecretStr("op-key"),
        retry=RetryPolicy(max_retries=max_retries, rng=random.Random(7)),
        transport=httpx.MockTransport(recorder),
        sleep=sleeps.append,
    )


@pytest.fixture
def sleeps() -> list[float]:
    return []


def test_get_sends_api_key_and_request_id(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(200, json={"id": "pi_1"}))
    with make_client(recorder, sleeps) as client:
        response = client.get("/api/payment-intents/pi_1", {"limit": 10, "after": None})
    request = recorder.requests[0]
    assert request.headers["Authorization"] == "Bearer op-key"
    assert request.headers["Accept"] == "application/json"
    assert request.headers["X-Request-Id"].startswith("ops-agent-")
    assert request.url.params == httpx.QueryParams({"limit": "10"})
    assert response.body == {"id": "pi_1"}
    assert response.status == 200
    assert response.next_after is None


def test_reads_next_page_cursor_and_request_id(sleeps: list[float]) -> None:
    recorder = Recorder(
        httpx.Response(200, json=[], headers={"X-Next-After": "c1", "X-Request-Id": "r9"})
    )
    with make_client(recorder, sleeps) as client:
        response = client.get("/api/events")
    assert response.next_after == "c1"
    assert response.request_id == "r9"


def test_get_pages_follows_cursor_until_the_last_page(sleeps: list[float]) -> None:
    recorder = Recorder(
        httpx.Response(200, json=[1], headers={"X-Next-After": "c1"}),
        httpx.Response(200, json=[2]),
    )
    with make_client(recorder, sleeps) as client:
        pages = [
            page.body for page in client.get_pages("/api/bank/lines", {"limit": 1}, max_pages=5)
        ]
    assert pages == [[1], [2]]
    assert recorder.requests[1].url.params["after"] == "c1"


def test_get_pages_stops_at_max_pages(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(200, json=[1], headers={"X-Next-After": "again"}))
    with make_client(recorder, sleeps) as client:
        pages = list(client.get_pages("/api/bank/lines", max_pages=3))
    assert len(pages) == 3


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (404, PayFlowNotFoundError),
        (401, PayFlowAuthError),
        (403, PayFlowAuthError),
        (400, PayFlowClientError),
        (422, PayFlowClientError),
    ],
)
def test_client_errors_are_typed_and_not_retried(
    sleeps: list[float], status: int, error_type: type[Exception]
) -> None:
    recorder = Recorder(httpx.Response(status, json=error_body(status, "SOME_CODE")))
    with make_client(recorder, sleeps) as client, pytest.raises(error_type) as info:
        client.get("/api/payment-intents/x")
    assert len(recorder.requests) == 1
    assert sleeps == []
    error = info.value
    assert isinstance(error, PayFlowClientError | PayFlowNotFoundError | PayFlowAuthError)
    assert error.status == status
    assert error.code == "SOME_CODE"
    assert error.request_id == "payflow-req-1"
    assert "SOME_CODE happened" in str(error)


def test_get_retries_a_503_then_succeeds(sleeps: list[float]) -> None:
    recorder = Recorder(
        httpx.Response(503, json=error_body(503, "UNAVAILABLE", retryable=True)),
        httpx.Response(503, text="<html>bad gateway</html>"),
        httpx.Response(200, json={"ok": True}),
    )
    with make_client(recorder, sleeps) as client:
        response = client.get("/api/outbox/c1")
    assert response.body == {"ok": True}
    assert len(recorder.requests) == 3
    assert len(sleeps) == 2
    ids = {request.headers["X-Request-Id"] for request in recorder.requests}
    assert len(ids) == 1, "a retry keeps the request id so PayFlow's logs line up"


def test_get_gives_up_after_max_retries(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(502, text=""))
    with make_client(recorder, sleeps, max_retries=2) as client, pytest.raises(PayFlowServerError):
        client.get("/api/outbox/c1")
    assert len(recorder.requests) == 3
    assert len(sleeps) == 2


def test_a_5xx_marked_not_retryable_is_not_retried(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(500, json=error_body(500, "INTERNAL", retryable=False)))
    with make_client(recorder, sleeps) as client, pytest.raises(PayFlowServerError):
        client.get("/api/ledger/invariants")
    assert len(recorder.requests) == 1


def test_get_retries_timeouts_then_raises_timeout(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.ReadTimeout("slow"))
    client = make_client(recorder, sleeps, max_retries=1)
    with client, pytest.raises(PayFlowTimeoutError) as info:
        client.get("/api/events")
    assert len(recorder.requests) == 2
    assert "unknown" not in str(info.value)


def test_get_retries_connection_errors(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.ConnectError("refused"), httpx.Response(200, json=[]))
    with make_client(recorder, sleeps) as client:
        assert client.get("/api/events").body == []
    assert len(recorder.requests) == 2


def test_connection_error_after_retries(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.ConnectError("refused"))
    client = make_client(recorder, sleeps, max_retries=0)
    with client, pytest.raises(PayFlowConnectionError):
        client.get("/api/events")


def test_post_is_never_retried_on_5xx(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(503, json=error_body(503, "UNAVAILABLE", retryable=True)))
    with make_client(recorder, sleeps) as client, pytest.raises(PayFlowServerError):
        client.post("/api/review-cases/rc1/resolve", {"action": "REQUIRE_REVERSAL"})
    assert len(recorder.requests) == 1
    assert sleeps == []


def test_post_timeout_says_the_outcome_is_unknown(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.ReadTimeout("slow"))
    with make_client(recorder, sleeps) as client, pytest.raises(PayFlowTimeoutError) as info:
        client.post("/api/review-cases/rc1/resolve", {"action": "REQUIRE_REVERSAL"})
    assert len(recorder.requests) == 1
    assert "outcome is unknown" in str(info.value)


def test_post_sends_body_and_idempotency_key(sleeps: list[float]) -> None:
    recorder = Recorder(
        httpx.Response(
            202, json={"status": "AWAITING_APPROVAL"}, headers={"Idempotent-Replayed": "true"}
        )
    )
    with make_client(recorder, sleeps) as client:
        response = client.post(
            "/api/review-cases/rc1/resolve", {"action": "REQUIRE_REVERSAL"}, idempotency_key="k-1"
        )
    request = recorder.requests[0]
    assert request.headers["Idempotency-Key"] == "k-1"
    assert json.loads(request.content) == {"action": "REQUIRE_REVERSAL"}
    assert response.status == 202
    assert response.replayed is True


def test_retry_after_header_sets_the_wait(sleeps: list[float]) -> None:
    recorder = Recorder(
        httpx.Response(
            429, json=error_body(429, "RATE_LIMITED", retryable=True), headers={"Retry-After": "2"}
        ),
        httpx.Response(200, json={}),
    )
    with make_client(recorder, sleeps) as client:
        client.get("/api/events")
    assert sleeps == [2.0]


def test_a_success_that_is_not_json_is_a_protocol_error(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(200, text="<html>login</html>"))
    with make_client(recorder, sleeps) as client, pytest.raises(PayFlowProtocolError):
        client.get("/api/events")


def test_an_empty_success_has_no_body(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(204))
    with make_client(recorder, sleeps) as client:
        assert client.get("/api/events").body is None


def test_api_path_encodes_each_segment() -> None:
    assert api_path("payment-intents", "pi_1", "case-file") == "/api/payment-intents/pi_1/case-file"
    assert api_path("payment-intents", "../../admin") == "/api/payment-intents/..%2F..%2Fadmin"


def test_from_settings_uses_base_url_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAYFLOW_BASE_URL", "http://payflow.test:8080")
    monkeypatch.setenv("PAYFLOW_API_KEY", "from-env")
    recorder = Recorder(httpx.Response(200, json={}))
    settings = Settings(_env_file=None)
    with PayFlowClient.from_settings(settings, transport=httpx.MockTransport(recorder)) as client:
        client.get("/api/events")
    assert str(recorder.requests[0].url) == "http://payflow.test:8080/api/events"
    assert recorder.requests[0].headers["Authorization"] == "Bearer from-env"


def test_response_keeps_the_raw_body(sleeps: list[float]) -> None:
    recorder = Recorder(httpx.Response(200, content=b'{"amount": 150000.00}'))
    with make_client(recorder, sleeps) as client:
        assert client.get("/api/x").raw == b'{"amount": 150000.00}'
