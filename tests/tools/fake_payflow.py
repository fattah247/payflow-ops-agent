"""A fake PayFlow for tool tests, answering from the hand-made fixtures."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

FIXTURES = Path(__file__).parent.parent / "fixtures" / "payflow_handmade"
PAYMENT = "6f1c2d3e-0a4b-4c5d-8e9f-0123456789ab"
BATCH = "b7a1c2d3-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
NOW = datetime(2026, 12, 18, 2, 30, tzinfo=UTC)


def fixture(name: str) -> Any:
    """A fixture parsed for editing (numbers become floats, so 150000.00 is sent as 150000.0)."""
    return json.loads((FIXTURES / name).read_text())


def fixture_text(name: str) -> str:
    """A fixture exactly as written, amounts and all."""
    return (FIXTURES / name).read_text()


class FakePayFlow:
    """Answers GETs by path from queued responses; the last response for a path repeats."""

    def __init__(self) -> None:
        self.routes: dict[str, list[httpx.Response]] = {}
        self.requests: list[httpx.Request] = []

    def on(self, path: str, body: Any, *, status: int = 200, next_after: str | None = None) -> None:
        headers = {"X-Next-After": next_after} if next_after else {}
        if isinstance(body, str):
            headers["Content-Type"] = "application/json"
            response = httpx.Response(status, content=body.encode(), headers=headers)
        else:
            response = httpx.Response(status, json=body, headers=headers)
        self.routes.setdefault(path, []).append(response)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.routes.get(request.url.path)
        if not queue:
            return httpx.Response(404, json={"status": 404, "code": "ROUTE_NOT_FOUND"})
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def params(self, path: str) -> list[dict[str, str]]:
        return [dict(r.url.params) for r in self.requests if r.url.path == path]
