"""`ops-agent mcp`: setup errors, the session it serves, and its trace."""

from pathlib import Path

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.mcp.session import McpSession
from payflow_ops_agent.tracing import read_trace
from payflow_ops_agent.tracing.events import SessionFinished, SessionStarted

Served = list[McpSession]


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Served:
    """Runs `ops-agent mcp` against a stand-in for the stdio loop."""
    sessions: Served = []
    monkeypatch.setattr(cli, "serve_stdio", sessions.append)
    monkeypatch.setenv("PAYFLOW_API_KEY", "agent-key")
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    return sessions


def test_needs_the_agent_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["mcp"]) == 2
    assert "PAYFLOW_API_KEY" in capsys.readouterr().err


def test_serves_read_tools_by_default(served: Served, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["mcp"]) == 0
    [session] = served
    assert "propose_reversal" not in session.toolbox.names
    assert session.max_tool_calls == 50
    err = capsys.readouterr()
    assert err.out == ""
    assert f"session {session.id}" in err.err
    assert "proposals allowed" not in err.err


def test_proposals_and_limit_from_flags(
    served: Served, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["mcp", "--allow-proposals", "--max-tool-calls", "5"]) == 0
    [session] = served
    assert session.toolbox.writes("propose_reversal")
    assert session.id.startswith("mcp-")
    assert "proposals allowed" in capsys.readouterr().err
    started, finished = read_trace(session.trace.path)
    assert session.trace.path.parent == tmp_path / "mcp"
    assert isinstance(started, SessionStarted)
    assert (started.allow_proposals, started.max_tool_calls) == (True, 5)
    assert isinstance(finished, SessionFinished)


def test_limit_from_the_environment(served: Served, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_MAX_TOOL_CALLS", "7")
    assert cli.main(["mcp"]) == 0
    assert served[0].max_tool_calls == 7


def test_a_limit_below_one_is_a_usage_error(
    served: Served, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["mcp", "--max-tool-calls", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err
    assert served == []


def test_a_bad_environment_limit_is_a_usage_error(
    served: Served, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MCP_MAX_TOOL_CALLS", "5000")
    assert cli.main(["mcp"]) == 2
    assert "mcp_max_tool_calls" in capsys.readouterr().err
    assert served == []
