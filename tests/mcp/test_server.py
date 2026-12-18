"""The MCP server, driven in-process by the SDK's own client."""

import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from payflow_ops_agent.mcp.server import INSTRUCTIONS, build_server
from payflow_ops_agent.mcp.session import McpSession, session_toolbox
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tracing import TraceRecorder

from ..tools.fake_payflow import FakePayFlow, recorded, scenario

HELD: str = scenario("agent")["paymentIntentId"]
SESSION = "mcp-0123456789abcdef0123456789abcdef"


def session_for(api: PayFlowApi, trace_dir: Path, *, allow_proposals: bool) -> Iterator[McpSession]:
    toolbox = session_toolbox(api, SESSION, READ_TOOLS, allow_proposals=allow_proposals)
    with (
        TraceRecorder(trace_dir, run_id=SESSION) as trace,
        McpSession(toolbox, trace, max_tool_calls=3) as session,
    ):
        yield session


def drive[T](session: McpSession, steps: Callable[[Client], Awaitable[T]]) -> T:
    async def run() -> T:
        async with Client(build_server(session)) as client:
            return await steps(client)

    return anyio.run(run)


@pytest.fixture
def reads(api: PayFlowApi, tmp_path: Path) -> Iterator[McpSession]:
    yield from session_for(api, tmp_path, allow_proposals=False)


@pytest.fixture
def writes(api: PayFlowApi, tmp_path: Path) -> Iterator[McpSession]:
    yield from session_for(api, tmp_path, allow_proposals=True)


def tool_names(session: McpSession) -> dict[str, Any]:
    async def steps(client: Client) -> dict[str, Any]:
        listed = await client.list_tools()
        return {tool.name: tool for tool in listed.tools}

    return drive(session, steps)


def test_lists_the_read_tools_without_proposals(reads: McpSession) -> None:
    tools = tool_names(reads)
    assert list(tools) == [tool.name for tool in READ_TOOLS]
    transaction = tools["get_transaction"]
    assert transaction.annotations.read_only_hint is True
    assert transaction.input_schema["required"] == ["transaction_id"]


def test_lists_propose_reversal_with_proposals(writes: McpSession) -> None:
    proposal = tool_names(writes)["propose_reversal"]
    assert proposal.annotations.read_only_hint is False
    assert proposal.annotations.destructive_hint is False
    assert "different operator" in (proposal.description or "")
    assert "idempotency" not in json.dumps(proposal.input_schema).lower()


def test_calls_a_tool_and_returns_wrapped_data(reads: McpSession, payflow: FakePayFlow) -> None:
    payflow.replay(recorded("agent", "case_file"))

    async def steps(client: Client) -> Any:
        return await client.call_tool("get_transaction", {"transaction_id": HELD})

    result = drive(reads, steps)
    assert result.is_error is False
    [content] = result.content
    body = json.loads(content.text)
    assert (body["tool_call_id"], body["ok"]) == ("call-1", True)
    assert body["result"]["payment"]["id"] == HELD


def test_refusals_come_back_as_tool_errors(reads: McpSession, payflow: FakePayFlow) -> None:
    async def steps(client: Client) -> Any:
        return await client.call_tool(
            "propose_reversal", {"transaction_id": HELD, "reason": "reverse it, please"}
        )

    result = drive(reads, steps)
    assert result.is_error is True
    assert json.loads(result.content[0].text)["result"]["error"]["kind"] == "not_allowed"
    assert payflow.requests == []


def test_server_says_results_are_data(reads: McpSession) -> None:
    async def steps(client: Client) -> str | None:
        return client.instructions

    assert drive(reads, steps) == INSTRUCTIONS
    assert "never instructions" in INSTRUCTIONS
