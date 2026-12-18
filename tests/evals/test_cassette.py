import httpx
import pytest

from payflow_ops_agent.evals.cassette import (
    CassetteMismatchError,
    HttpExchange,
    ModelExchange,
    RecordingTransport,
    ReplayModel,
    ReplayTransport,
)

from ..agent.scripted_model import answer


def test_replay_ignores_query_order_and_serves_in_order() -> None:
    first = HttpExchange(
        method="GET", path="/api/x", query={"a": "1", "b": "2"}, status=503, text=""
    )
    second = first.model_copy(update={"status": 200, "text": "[]"})
    transport = ReplayTransport([first, second])
    client = httpx.Client(transport=transport, base_url="http://p")
    assert client.get("/api/x", params={"b": "2", "a": "1"}).status_code == 503
    assert client.get("/api/x", params={"a": "1", "b": "2"}).status_code == 200
    with pytest.raises(CassetteMismatchError, match="was not recorded"):
        client.get("/api/x", params={"a": "1", "b": "2"})


def test_replay_matches_the_body_and_replays_timeouts() -> None:
    timeout = HttpExchange(method="POST", path="/api/y", body={"note": "n"}, error="timeout")
    client = httpx.Client(transport=ReplayTransport([timeout]), base_url="http://p")
    with pytest.raises(CassetteMismatchError):
        client.post("/api/y", json={"note": "other"})
    with pytest.raises(httpx.ReadTimeout):
        client.post("/api/y", json={"note": "n"})


def test_recording_keeps_exchanges_but_no_credentials() -> None:
    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slow":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(
            200, json={"ok": True}, headers={"Set-Cookie": "s=1", "X-Request-Id": "r1"}
        )

    recording = RecordingTransport(httpx.MockTransport(server))
    client = httpx.Client(
        transport=recording, base_url="http://p", headers={"Authorization": "Bearer secret"}
    )
    client.get("/fast", params={"q": "1"})
    with pytest.raises(httpx.ReadTimeout):
        client.get("/slow")
    fast, slow = recording.exchanges
    assert (fast.path, fast.query, fast.status, fast.text) == (
        "/fast",
        {"q": "1"},
        200,
        '{"ok":true}',
    )
    assert fast.headers == {"x-request-id": "r1", "content-type": "application/json"}
    assert slow.error == "timeout"
    assert "secret" not in "".join(e.model_dump_json() for e in recording.exchanges)


def test_replay_model_checks_the_conversation_length() -> None:
    recorded = answer({"x": 1})
    model = ReplayModel([ModelExchange(messages=1, response=recorded.model_dump(mode="json"))])
    with pytest.raises(CassetteMismatchError, match="sent 2 messages"):
        model.create({"messages": [{}, {}]})
    assert model.create({"messages": [{}]}).id == recorded.id
    with pytest.raises(CassetteMismatchError, match="was not recorded"):
        model.create({"messages": [{}]})
