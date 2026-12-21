"""An MCP session over the agent's toolbox: limit, proposals, data wrapping and trace."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from payflow_ops_agent.mcp.session import CallResult, McpSession, session_toolbox
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tracing import TraceRecorder, read_trace
from payflow_ops_agent.tracing.events import SessionFinished, SessionStarted, ToolCall

from ..tools.fake_payflow import FakePayFlow, recorded, scenario

HELD: str = scenario("agent")["paymentIntentId"]
SESSION = "mcp-0123456789abcdef0123456789abcdef"
REASON = "The provider reported FAILED after the capture; reverse the payment."
PROPOSE = {"transaction_id": HELD, "reason": REASON}


def open_session(
    api: PayFlowApi, trace_dir: Path, *, allow_proposals: bool = False, limit: int = 50
) -> Iterator[McpSession]:
    toolbox = session_toolbox(api, SESSION, READ_TOOLS, allow_proposals=allow_proposals)
    with (
        TraceRecorder(trace_dir, run_id=SESSION) as trace,
        McpSession(toolbox, trace, max_tool_calls=limit) as session,
    ):
        yield session


@pytest.fixture
def reads(api: PayFlowApi, tmp_path: Path) -> Iterator[McpSession]:
    yield from open_session(api, tmp_path)


@pytest.fixture
def writes(api: PayFlowApi, tmp_path: Path) -> Iterator[McpSession]:
    yield from open_session(api, tmp_path, allow_proposals=True)


def body(result: CallResult) -> dict[str, Any]:
    parsed: dict[str, Any] = json.loads(result.text)
    return parsed


def posts(payflow: FakePayFlow) -> list[str]:
    return [request.url.path for request in payflow.requests if request.method == "POST"]


def trace_of(session: McpSession) -> list[Any]:
    return read_trace(session.trace.path)


def test_read_tools_only_without_proposals(reads: McpSession, payflow: FakePayFlow) -> None:
    assert reads.toolbox.names == [tool.name for tool in READ_TOOLS]
    assert "propose_reversal" not in reads.toolbox.names
    result = reads.call("propose_reversal", PROPOSE)
    assert result.is_error
    assert body(result)["result"]["error"]["kind"] == "not_allowed"
    assert payflow.requests == []


def test_results_are_wrapped_as_data(reads: McpSession, payflow: FakePayFlow) -> None:
    payflow.replay(recorded("agent", "case_file"))
    result = reads.call("get_transaction", {"transaction_id": HELD})
    assert not result.is_error
    wrapped = body(result)
    assert wrapped["tool_call_id"] == "call-1"
    assert wrapped["tool"] == "get_transaction"
    assert wrapped["ok"] is True
    assert wrapped["result"]["payment"]["id"] == HELD


def test_payflow_errors_are_error_results(reads: McpSession, payflow: FakePayFlow) -> None:
    missing = recorded("common", "error_case_file_not_found")
    payflow.replay(missing)
    payment = missing["request"]["path"].split("/")[3]
    result = reads.call("get_transaction", {"transaction_id": payment})
    assert result.is_error
    assert body(result)["result"]["error"]["kind"] == "not_found"


def test_proposals_listed_and_keyed_to_the_session(
    writes: McpSession, payflow: FakePayFlow
) -> None:
    assert writes.toolbox.writes("propose_reversal")
    assert not writes.toolbox.writes("get_transaction")
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    result = writes.call("propose_reversal", PROPOSE)
    assert not result.is_error
    proposal = body(result)["result"]
    key = f"ops-agent-{SESSION}-reversal-{HELD}"
    assert proposal["status"] == "proposed"
    assert proposal["idempotency_key"] == key
    # PayFlow stores idempotency keys in varchar(100) columns.
    assert len(key) <= 100
    [post] = [request for request in payflow.requests if request.method == "POST"]
    assert post.headers["Idempotency-Key"] == key


def test_one_proposal_per_payment_per_session(writes: McpSession, payflow: FakePayFlow) -> None:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    writes.call("propose_reversal", PROPOSE)
    again = writes.call("propose_reversal", PROPOSE)
    assert again.is_error
    error = body(again)["result"]["error"]
    assert error["kind"] == "not_allowed"
    assert f"ops-agent-{SESSION}-reversal-{HELD}" in error["message"]
    assert len(posts(payflow)) == 1


def test_a_proposal_that_wrote_nothing_still_counts(
    writes: McpSession, payflow: FakePayFlow
) -> None:
    payflow.replay(recorded("agent", "case_file_after_proposal"))
    first = writes.call("propose_reversal", PROPOSE)
    assert body(first)["result"]["status"] == "already_proposed"
    assert writes.call("propose_reversal", PROPOSE).is_error
    assert posts(payflow) == []


def test_invalid_proposal_arguments_dont_use_up_the_payment(
    writes: McpSession, payflow: FakePayFlow
) -> None:
    bad = writes.call("propose_reversal", {"transaction_id": HELD, "reason": "short"})
    assert body(bad)["result"]["error"]["kind"] == "invalid_arguments"
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    assert body(writes.call("propose_reversal", PROPOSE))["result"]["status"] == "proposed"


def test_calls_past_the_limit_are_not_run(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.replay(recorded("agent", "case_file"))
    sessions = open_session(api, tmp_path, limit=2)
    session = next(sessions)
    for _ in range(2):
        assert not session.call("get_transaction", {"transaction_id": HELD}).is_error
    sent = len(payflow.requests)
    over = session.call("get_transaction", {"transaction_id": HELD})
    assert over.is_error
    assert body(over)["result"]["error"]["kind"] == "over_budget"
    assert len(payflow.requests) == sent
    next(sessions, None)
    events = trace_of(session)
    assert isinstance(events[-2], ToolCall)
    assert events[-2].error_kind == "over_budget"
    finished = events[-1]
    assert isinstance(finished, SessionFinished)
    assert (finished.tool_calls, finished.over_limit) == (3, 1)


def test_unknown_tools_count_toward_the_limit(api: PayFlowApi, tmp_path: Path) -> None:
    sessions = open_session(api, tmp_path, limit=1)
    session = next(sessions)
    assert body(session.call("move_money", {}))["result"]["error"]["kind"] == "not_allowed"
    assert body(session.call("move_money", {}))["result"]["error"]["kind"] == "over_budget"


def test_the_trace_opens_and_closes_the_session(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.replay(recorded("agent", "case_file"))
    sessions = open_session(api, tmp_path, allow_proposals=True)
    session = next(sessions)
    session.call("get_transaction", {"transaction_id": HELD})
    next(sessions, None)
    started, call, finished = trace_of(session)
    assert session.trace.path == tmp_path / f"{SESSION}.jsonl"
    assert isinstance(started, SessionStarted)
    assert started.allow_proposals
    assert started.max_tool_calls == 50
    assert "propose_reversal" in started.tools
    assert isinstance(call, ToolCall)
    assert (call.tool_call_id, call.tool, call.ok) == ("call-1", "get_transaction", True)
    assert isinstance(finished, SessionFinished)


def test_a_limit_below_one_is_refused(api: PayFlowApi, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        next(open_session(api, tmp_path, limit=0))
