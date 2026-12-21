"""A scripted stand-in for the Messages API over HTTP, so the real SDK, CLI and API run end to end.

Point ANTHROPIC_BASE_URL at it. It never forwards anything: no request leaves this machine. Each run
reads the payment with get_transaction, then answers `healthy` citing that call; a run started
with "SMOKE-PROPOSE" in its task asks for propose_reversal before answering.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PAYMENT = re.compile(r"Payment ([0-9a-f-]{36})")


def _message(content: list[dict[str, Any]], stop_reason: str, model: str) -> dict[str, Any]:
    return {
        "id": "msg_smoke",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 400,
            "output_tokens": 60,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, list):
            results += [block for block in content if block.get("type") == "tool_result"]
    return results


def reply(request: dict[str, Any]) -> dict[str, Any]:
    """The scripted answer to one Messages API request."""
    messages: list[dict[str, Any]] = request["messages"]
    first = messages[0]["content"]
    task = first if isinstance(first, str) else json.dumps(first)
    found = PAYMENT.search(task)
    payment = found.group(1) if found else "00000000-0000-0000-0000-000000000000"
    model = str(request.get("model", "smoke"))
    done = _tool_results(messages)
    offered = {tool["name"] for tool in request.get("tools", [])}
    wants_proposal = "SMOKE-PROPOSE" in task and "propose_reversal" in offered
    if not done:
        call = {"type": "tool_use", "id": "toolu_smoke_1", "name": "get_transaction"}
        return _message([{**call, "input": {"transaction_id": payment}}], "tool_use", model)
    if wants_proposal and len(done) == 1:
        call = {"type": "tool_use", "id": "toolu_smoke_2", "name": "propose_reversal"}
        args = {"transaction_id": payment, "reason": "Smoke test: the provider contradicted it."}
        return _message([{**call, "input": args}], "tool_use", model)
    answer = {
        "transaction_id": payment,
        "classification": "healthy",
        "summary": "Smoke-test answer from a scripted model.",
        "evidence": [{"tool_call_id": "toolu_smoke_1", "finding": "the case file was read"}],
        "recommended_action": "None.",
        "confidence": 0.5,
    }
    return _message([{"type": "text", "text": json.dumps(answer)}], "end_turn", model)


class FakeModel:
    """Serves the script on host:port in a background thread; records every request it got."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.requests: list[dict[str, Any]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.requests.append(body)
                payload = json.dumps(reply(body)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeModel":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
