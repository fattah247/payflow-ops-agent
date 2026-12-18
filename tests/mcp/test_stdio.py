"""`ops-agent mcp` as a client starts it: a subprocess speaking MCP over stdin and stdout."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp import Client, StdioServerParameters

from payflow_ops_agent.tracing import read_trace

START = "import sys; from payflow_ops_agent.cli import main; sys.exit(main(['mcp']))"


def test_serves_over_stdio_and_closes_the_trace(tmp_path: Path) -> None:
    env = {
        "PATH": os.environ["PATH"],
        "PAYFLOW_API_KEY": "agent-key",
        "TRACE_DIR": str(tmp_path),
        "MCP_MAX_TOOL_CALLS": "1",
    }
    # cwd is the empty tmp_path so no developer .env is read.
    server = StdioServerParameters(
        command=sys.executable, args=["-c", START], env=env, cwd=tmp_path
    )

    async def session() -> tuple[list[str], list[Any]]:
        async with Client(server) as client:
            listed = await client.list_tools()
            results = [await client.call_tool("move_money", {}) for _ in range(2)]
            return [tool.name for tool in listed.tools], results

    names, results = anyio.run(session)
    assert "get_transaction" in names
    assert "propose_reversal" not in names
    kinds = [json.loads(r.content[0].text)["result"]["error"]["kind"] for r in results]
    assert kinds == ["not_allowed", "over_budget"]
    [trace] = (tmp_path / "mcp").glob("mcp-*.jsonl")
    assert [event.type for event in read_trace(trace)] == [
        "session_started",
        "tool_call",
        "tool_call",
        "session_finished",
    ]
