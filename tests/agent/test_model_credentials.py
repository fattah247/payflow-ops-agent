"""No model credentials stop a run before it starts; the MCP server needs none."""

from pathlib import Path

import pytest
from pydantic import SecretStr

from payflow_ops_agent import cli
from payflow_ops_agent.agent.model import AnthropicModel
from payflow_ops_agent.settings import MissingSettingError, Settings

PAYMENT = "00000000-0000-0000-0000-000000000001"


@pytest.fixture(autouse=True)
def no_anthropic_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The SDK also looks for `ant` profiles under ~/.config/anthropic: make home empty."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_no_credentials_is_a_missing_setting() -> None:
    with pytest.raises(MissingSettingError, match="ANTHROPIC_API_KEY"):
        AnthropicModel.from_settings(Settings())


def test_an_empty_key_counts_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(MissingSettingError, match="ANTHROPIC_API_KEY"):
        AnthropicModel.from_settings(Settings())


def test_a_key_in_settings_is_used() -> None:
    AnthropicModel.from_settings(Settings(anthropic_api_key=SecretStr("sk-test-key")))


def test_an_auth_token_from_the_environment_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-from-env")
    AnthropicModel.from_settings(Settings())


@pytest.fixture
def agent_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Everything a run needs except model credentials; PayFlow can't be reached."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "agent-key")
    monkeypatch.setenv("PAYFLOW_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))


@pytest.mark.usefixtures("agent_settings")
def test_diagnose_exits_2_before_any_payflow_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "traces").exists() or not any((tmp_path / "traces").iterdir())


@pytest.mark.usefixtures("agent_settings")
def test_serve_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[object] = []
    monkeypatch.setattr(cli, "run_server", lambda *args: started.append(args))
    monkeypatch.setenv("OPS_AGENT_API_KEY", "test-key-0123456789abcdef")
    assert cli.main(["serve"]) == cli.EXIT_USAGE
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert started == []


@pytest.mark.usefixtures("agent_settings")
def test_mcp_needs_no_model_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[object] = []
    monkeypatch.setattr(cli, "serve_stdio", served.append)
    assert cli.main(["mcp"]) == 0
    assert len(served) == 1
