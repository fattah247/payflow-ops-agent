"""`ops-agent serve`: what it refuses to start without, and what it starts."""

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from payflow_ops_agent import cli
from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.settings import Settings
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox

from ..agent.scripted_model import ScriptedModel

KEY = "test-key-0123456789abcdef"


class Started:
    def __init__(self) -> None:
        self.agents: list[bool] = []
        self.servers: list[tuple[FastAPI, str, int]] = []


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: PayFlowApi) -> Started:
    seen = Started()

    def build_agent(settings: Settings, *, allow_proposals: bool) -> Agent:
        seen.agents.append(allow_proposals)
        return Agent(
            ScriptedModel(),
            "claude-opus-5-5",
            ToolBox(api, READ_TOOLS),
            Limits(),
            tmp_path,
            allow_proposals=allow_proposals,
        )

    def run_server(app: FastAPI, host: str, port: int) -> None:
        seen.servers.append((app, host, port))

    monkeypatch.setattr(cli, "build_agent", build_agent)
    monkeypatch.setattr(cli, "run_server", run_server)
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("OPS_AGENT_API_KEY", KEY)
    return seen


def test_starts_on_localhost_with_reads_only(
    started: Started, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["serve"]) == 0
    [(app, host, port)] = started.servers
    assert (host, port) == ("127.0.0.1", 8000)
    assert started.agents == [False]
    assert capsys.readouterr().err == ""
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.post("/diagnoses", json={}, headers={"X-API-Key": "nope"}).status_code == 401


def test_refuses_to_start_without_a_key(
    started: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPS_AGENT_API_KEY")
    assert cli.main(["serve"]) == 2
    assert "OPS_AGENT_API_KEY" in capsys.readouterr().err
    assert started.servers == []


def test_refuses_a_short_key(
    started: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPS_AGENT_API_KEY", "abc-0123456789")
    assert cli.main(["serve"]) == 2
    err = capsys.readouterr().err
    assert "shorter than 16 characters" in err
    assert "abc-0123456789" not in err
    assert started.servers == []


def test_proposals_when_the_server_allows_them(
    started: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPS_AGENT_API_ALLOW_PROPOSALS", "true")
    assert cli.main(["serve"]) == 0
    assert started.agents == [False, True]
    assert "requests may ask for proposals" in capsys.readouterr().err


def test_warns_when_listening_beyond_this_machine(
    started: Started, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert started.servers[0][1:] == ("0.0.0.0", 9000)
    assert "not just this machine" in capsys.readouterr().err


def test_no_bind_warning_inside_the_container(
    started: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPS_AGENT_IN_CONTAINER", "true")
    monkeypatch.setenv("OPS_AGENT_API_ALLOW_PROPOSALS", "true")
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 0
    assert started.servers[0][1] == "0.0.0.0"
    err = capsys.readouterr().err
    assert "not just this machine" not in err
    # Only the bind warning is the container's to drop; the proposals notice stays.
    assert "requests may ask for proposals" in err


def test_an_explicit_false_flag_still_warns(
    started: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPS_AGENT_IN_CONTAINER", "false")
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 0
    assert "not just this machine" in capsys.readouterr().err


def test_the_image_sets_the_container_flag() -> None:
    dockerfile = Path(__file__).parents[2] / "Dockerfile"
    assert "OPS_AGENT_IN_CONTAINER=true" in dockerfile.read_text()


@pytest.mark.parametrize("host", ["localhost", "::1", "127.0.0.2"])
def test_loopback_hosts_need_no_warning(
    started: Started, host: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["serve", "--host", host]) == 0
    assert capsys.readouterr().err == ""


def test_a_bad_port_is_a_usage_error(started: Started) -> None:
    assert cli.main(["serve", "--port", "0"]) == 2
    assert started.servers == []


def test_needs_the_agent_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    servers: list[Any] = []
    monkeypatch.setattr(cli, "run_server", lambda *args: servers.append(args))
    monkeypatch.setenv("OPS_AGENT_API_KEY", KEY)
    monkeypatch.setenv("PAYFLOW_API_KEY", "agent-key")
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    assert cli.main(["serve"]) == 2
    assert "ANTHROPIC_MODEL" in capsys.readouterr().err
    assert servers == []
