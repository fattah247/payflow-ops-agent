"""One MCP session: the agent's toolbox with a call limit, one proposal per payment, and a trace.

The client's model drives the session, so the agent's per-run budgets don't apply. The limit on
tool calls does, and every call, run or refused, goes to the session's trace.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from pydantic import ValidationError

from payflow_ops_agent.agent.loop import EVIDENCE_ERROR_KINDS
from payflow_ops_agent.agent.prompt import tool_result_text
from payflow_ops_agent.tools.base import Tool
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.registry import ToolBox, ToolError, ToolOutcome
from payflow_ops_agent.tools.write_tools import (
    PROPOSE_REVERSAL,
    ProposeInput,
    idempotency_key,
    propose_reversal_tool,
)
from payflow_ops_agent.tracing import TraceRecorder

DEFAULT_MAX_TOOL_CALLS = 50


def new_session_id() -> str:
    return f"mcp-{uuid.uuid4().hex}"


def session_toolbox(
    api: PayFlowApi,
    session_id: str,
    read_tools: Sequence[Tool[Any, Any]],
    *,
    allow_proposals: bool,
) -> ToolBox:
    """The read tools, plus propose_reversal keyed to this session when proposals are on."""
    tools = list(read_tools)
    if allow_proposals:
        tools.append(propose_reversal_tool(session_id))
    return ToolBox(api, tools, allow_writes=allow_proposals)


@dataclass(frozen=True)
class CallResult:
    text: str
    is_error: bool


class McpSession:
    def __init__(
        self,
        toolbox: ToolBox,
        trace: TraceRecorder,
        *,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("an MCP session needs a tool-call limit of at least 1")
        self.id = trace.run_id
        self.toolbox = toolbox
        self.trace = trace
        self.max_tool_calls = max_tool_calls
        self.over_limit = 0
        self._timer = timer
        self._started = timer()
        self._calls = 0
        self._proposed: set[str] = set()
        # Calls may arrive on several worker threads; the limit and proposal checks need order.
        self._lock = threading.Lock()

    def __enter__(self) -> Self:
        self.trace.session_started(
            allow_proposals=self.toolbox.allows_writes,
            max_tool_calls=self.max_tool_calls,
            tools=self.toolbox.names,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.trace.session_finished(
            over_limit=self.over_limit, latency_ms=(self._timer() - self._started) * 1000
        )

    def call(self, name: str, arguments: Mapping[str, Any]) -> CallResult:
        with self._lock:
            self._calls += 1
            call_id = f"call-{self._calls}"
            started = self._timer()
            if self._calls > self.max_tool_calls:
                self.over_limit += 1
                self._record(call_id, name, arguments, None, started)
                return CallResult(over_limit_text(call_id, self.max_tool_calls), is_error=True)
            outcome = self._run(name, arguments)
            self._record(call_id, name, arguments, outcome, started)
            return CallResult(tool_result_text(call_id, outcome), is_error=not outcome.ok)

    def _run(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        payment = _proposal_payment(name, arguments)
        if payment is None:
            return self.toolbox.run(name, arguments)
        if payment in self._proposed:
            key = idempotency_key(self.id, payment)
            message = (
                f"propose_reversal already ran for payment {payment} in this session (key {key})."
                " Check its review case in PayFlow; proposing again needs a new session."
            )
            return ToolOutcome(tool=name, error=ToolError(kind="not_allowed", message=message))
        outcome = self.toolbox.run(name, arguments)
        if outcome.ok or (outcome.error and outcome.error.kind in EVIDENCE_ERROR_KINDS):
            self._proposed.add(payment)
        return outcome

    def _record(
        self,
        call_id: str,
        name: str,
        arguments: Mapping[str, Any],
        outcome: ToolOutcome | None,
        started: float,
    ) -> None:
        kind: str | None
        if outcome is None:
            ok, kind = False, "over_budget"
            summary = f"not run: the session's {self.max_tool_calls} tool calls are used up"
        else:
            ok, kind = outcome.ok, outcome.error.kind if outcome.error else None
            summary = outcome.summary()
        self.trace.tool_call(
            step=self._calls,
            tool_call_id=call_id,
            tool=name,
            arguments=dict(arguments),
            ok=ok,
            summary=summary,
            error_kind=kind,
            latency_ms=(self._timer() - started) * 1000,
        )


def over_limit_text(call_id: str, max_tool_calls: int) -> str:
    body = {
        "tool_call_id": call_id,
        "ok": False,
        "result": {
            "error": {
                "kind": "over_budget",
                "message": f"Not run: this session's {max_tool_calls} tool calls are used up."
                " Start a new session to go on.",
            }
        },
    }
    return json.dumps(body, separators=(",", ":"))


def _proposal_payment(name: str, arguments: Mapping[str, Any]) -> str | None:
    """The payment a propose_reversal call is about, once its arguments are valid."""
    if name != PROPOSE_REVERSAL:
        return None
    try:
        return str(ProposeInput.model_validate(dict(arguments)).transaction_id)
    except ValidationError:
        return None
