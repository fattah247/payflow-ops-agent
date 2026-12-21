"""A fake PayFlow for tool tests, answering with responses recorded from a real PayFlow."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

RECORDED = Path(__file__).parent.parent / "fixtures" / "payflow"
NOW = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)


def recorded(scenario: str, name: str) -> dict[str, Any]:
    """One recorded call: {"request": {...}, "response": {"status", "headers", "body"}}."""
    envelope: dict[str, Any] = json.loads((RECORDED / scenario / f"{name}.json").read_text())
    return envelope


def scenario(name: str) -> dict[str, Any]:
    """The ids a recorded scenario was built with (from index.json)."""
    index = json.loads((RECORDED / "index.json").read_text())
    ids: dict[str, Any] = index["scenarios"][name]
    return ids


class FakePayFlow:
    """Answers GETs by path from queued responses; the last response for a path repeats."""

    def __init__(self) -> None:
        self.routes: dict[str, list[httpx.Response | Exception]] = {}
        self.requests: list[httpx.Request] = []

    def on(
        self,
        path: str,
        body: Any,
        *,
        status: int = 200,
        next_after: str | None = None,
        replayed: bool = False,
    ) -> None:
        headers = {"X-Next-After": next_after} if next_after else {}
        if replayed:
            headers["Idempotent-Replayed"] = "true"
        if isinstance(body, str):
            headers["Content-Type"] = "application/json"
            response = httpx.Response(status, content=body.encode(), headers=headers)
        else:
            response = httpx.Response(status, json=body, headers=headers)
        self.routes.setdefault(path, []).append(response)

    def fail(self, path: str, error: Exception) -> None:
        """Answer the next request to `path` by raising `error` (e.g. a timeout)."""
        self.routes.setdefault(path, []).append(error)

    def replay(self, envelope: dict[str, Any], *, body: Any = None) -> str:
        """Serve a recorded response at its recorded path (optionally with an edited body)."""
        path: str = envelope["request"]["path"]
        response = envelope["response"]
        self.on(
            path,
            response["body"] if body is None else body,
            status=response["status"],
            next_after=response["headers"].get("x-next-after"),
            replayed=response["headers"].get("idempotent-replayed") == "true",
        )
        return path

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.routes.get(request.url.path)
        if not queue:
            return httpx.Response(404, json={"status": 404, "code": "ROUTE_NOT_FOUND"})
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def params(self, path: str) -> list[dict[str, str]]:
        return [dict(r.url.params) for r in self.requests if r.url.path == path]

    def sent_recorded_query(self, envelope: dict[str, Any]) -> bool:
        """Whether some request carried every query parameter the recorded call had."""
        wanted = {key: str(value) for key, value in envelope["request"]["query"].items()}
        sent = self.params(envelope["request"]["path"])
        return any(wanted.items() <= params.items() for params in sent)
