"""Cassettes: one scenario run's model responses and PayFlow exchanges, recorded and replayed.

Recording wraps the real Anthropic client and the real HTTP transport. Replaying serves the same
answers back with no network, and fails loudly when the agent asks for anything not recorded or
leaves a recorded answer unused, so a replayed run either repeats the recorded one or reports
that it diverged.
"""

import json
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from anthropic.types import Message
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from payflow_ops_agent.agent.model import Model
from payflow_ops_agent.retrieval.search import Passage, Searcher


class CassetteMismatchError(Exception):
    """The replayed run asked for something the cassette did not record."""


class _CassetteModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelExchange(_CassetteModel):
    messages: int = Field(ge=1, description="How many messages the request carried.")
    response: dict[str, JsonValue]
    latency_ms: float = 0.0


class HttpExchange(_CassetteModel):
    method: str
    path: str
    query: dict[str, str] = {}
    body: JsonValue = None
    status: int | None = None
    headers: dict[str, str] = {}
    text: str | None = None
    error: Literal["timeout", "connect"] | None = None
    latency_ms: float = 0.0

    def key(self) -> str:
        return _request_key(self.method, self.path, self.query, self.body)


class RunbookPassage(_CassetteModel):
    path: str
    heading_path: str
    text: str
    commit: str
    score: float


class RunbookSearch(_CassetteModel):
    """One search_runbooks call: what was asked, and the passages it returned."""

    query: str
    k: int
    passages: list[RunbookPassage]


class Cassette(_CassetteModel):
    version: Literal[1] = 1
    scenario: str
    allow_proposals: bool
    model: str
    payflow_commit: str
    recorded_at: datetime
    run_id: str
    payment_intent_id: str
    limits: dict[str, float]
    run_latency_ms: float = 0.0
    model_exchanges: list[ModelExchange] = []
    http_exchanges: list[HttpExchange] = []
    # The commit search_runbooks searched; None means the run didn't offer the tool.
    runbook_commit: str | None = None
    runbook_searches: list[RunbookSearch] = []
    # Whether the run asked once for an uncited runbook step. Recordings made before that
    # behaviour existed don't have the field, and replay them with it off, as they ran.
    runbook_step_retry: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Cassette":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def cassette_name(scenario: str, allow_proposals: bool) -> str:
    return f"{scenario}--proposals-{'on' if allow_proposals else 'off'}.json"


def _request_key(method: str, path: str, query: Mapping[str, str], body: JsonValue) -> str:
    return json.dumps([method.upper(), path, sorted(query.items()), body], sort_keys=True)


def _body(request: httpx.Request) -> JsonValue:
    if not request.content:
        return None
    try:
        value: JsonValue = json.loads(request.content)
    except ValueError:
        return request.content.decode("utf-8", errors="replace")
    return value


class ReplayModel:
    """Serves the recorded model responses in order."""

    def __init__(self, exchanges: list[ModelExchange]) -> None:
        self._exchanges = list(exchanges)
        self.served = 0

    def create(self, request: Mapping[str, Any]) -> Message:
        if self.served >= len(self._exchanges):
            raise CassetteMismatchError(
                f"model call {self.served + 1} was not recorded ({len(self._exchanges)} were)"
            )
        exchange = self._exchanges[self.served]
        sent = len(request["messages"])
        if sent != exchange.messages:
            raise CassetteMismatchError(
                f"model call {self.served + 1} sent {sent} messages; the recording sent"
                f" {exchange.messages}"
            )
        self.served += 1
        return Message.model_validate(exchange.response)

    @property
    def unused(self) -> int:
        return len(self._exchanges) - self.served


class RecordingModel:
    """Wraps a real model and keeps each response for the cassette."""

    def __init__(self, inner: Model, clock: Callable[[], float] = time.perf_counter) -> None:
        self._inner = inner
        self._clock = clock
        self.exchanges: list[ModelExchange] = []

    def create(self, request: Mapping[str, Any]) -> Message:
        started = self._clock()
        message = self._inner.create(request)
        self.exchanges.append(
            ModelExchange(
                messages=len(request["messages"]),
                response=message.model_dump(mode="json"),
                latency_ms=(self._clock() - started) * 1000,
            )
        )
        return message


class RecordingSearcher:
    """Wraps the real runbook search and keeps each call's results for the cassette."""

    def __init__(self, inner: Searcher) -> None:
        self._inner = inner
        self.searches: list[RunbookSearch] = []

    @property
    def commit(self) -> str:
        return self._inner.commit

    def search(self, query: str, k: int) -> list[Passage]:
        passages = self._inner.search(query, k)
        self.searches.append(
            RunbookSearch(
                query=query,
                k=k,
                passages=[RunbookPassage(**vars(passage)) for passage in passages],
            )
        )
        return passages


class ReplaySearcher:
    """Answers each search with the recorded results for the same query and k, in order."""

    def __init__(self, commit: str, searches: list[RunbookSearch]) -> None:
        self._commit = commit
        self._queues: dict[tuple[str, int], list[RunbookSearch]] = {}
        for search in searches:
            self._queues.setdefault((search.query, search.k), []).append(search)
        self.served: list[list[Passage]] = []

    @property
    def commit(self) -> str:
        return self._commit

    def search(self, query: str, k: int) -> list[Passage]:
        queue = self._queues.get((query, k))
        if not queue:
            raise CassetteMismatchError(f"search_runbooks({query!r}, k={k}) was not recorded")
        passages = [Passage(**passage.model_dump()) for passage in queue.pop(0).passages]
        self.served.append(passages)
        return passages

    @property
    def unused(self) -> int:
        return sum(len(queue) for queue in self._queues.values())


class ReplayTransport(httpx.BaseTransport):
    """Answers each request with the recorded exchange for the same method, path, query, body."""

    def __init__(self, exchanges: list[HttpExchange]) -> None:
        self._queues: dict[str, list[HttpExchange]] = {}
        for exchange in exchanges:
            self._queues.setdefault(exchange.key(), []).append(exchange)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        query = dict(request.url.params)
        key = _request_key(request.method, request.url.path, query, _body(request))
        queue = self._queues.get(key)
        if not queue:
            raise CassetteMismatchError(
                f"{request.method} {request.url.path} {query} was not recorded"
            )
        exchange = queue.pop(0)
        if exchange.error == "timeout":
            raise httpx.ReadTimeout("recorded timeout", request=request)
        if exchange.error == "connect":
            raise httpx.ConnectError("recorded connection failure", request=request)
        assert exchange.status is not None
        return httpx.Response(
            exchange.status,
            headers=exchange.headers,
            content=(exchange.text or "").encode("utf-8"),
            request=request,
        )

    @property
    def unused(self) -> int:
        return sum(len(queue) for queue in self._queues.values())


KEPT_HEADERS = ("content-type", "x-next-after", "x-request-id", "idempotent-replayed")


class RecordingTransport(httpx.BaseTransport):
    """Wraps a real transport and keeps each exchange; credentials are never kept."""

    def __init__(
        self, inner: httpx.BaseTransport, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._inner = inner
        self._clock = clock
        self.exchanges: list[HttpExchange] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        started = self._clock()
        try:
            response = self._inner.handle_request(request)
            response.read()
        except httpx.TimeoutException:
            self.exchanges.append(_exchange(request, error="timeout"))
            raise
        except httpx.TransportError:
            self.exchanges.append(_exchange(request, error="connect"))
            raise
        headers = {k: v for k, v in response.headers.items() if k.lower() in KEPT_HEADERS}
        self.exchanges.append(
            _exchange(
                request,
                status=response.status_code,
                headers=headers,
                text=response.text,
                latency_ms=(self._clock() - started) * 1000,
            )
        )
        return response


def _exchange(
    request: httpx.Request,
    *,
    status: int | None = None,
    headers: dict[str, str] | None = None,
    text: str | None = None,
    error: Literal["timeout", "connect"] | None = None,
    latency_ms: float = 0.0,
) -> HttpExchange:
    return HttpExchange(
        method=request.method,
        path=request.url.path,
        query=dict(request.url.params),
        body=_body(request),
        status=status,
        headers=headers or {},
        text=text,
        error=error,
        latency_ms=latency_ms,
    )
