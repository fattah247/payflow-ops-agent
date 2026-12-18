import json
from pathlib import Path
from typing import Any

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.agent import Agent, Limits, RunResult
from payflow_ops_agent.diagnosis import Diagnosis, PossibleProposal
from payflow_ops_agent.settings import Settings
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tracing import Usage, read_trace, render_trace

from .agent.scripted_model import ScriptedModel, answer, calls, tool_use
from .tools.fake_payflow import FakePayFlow, recorded, scenario

PAYMENT: str = scenario("open_review_case")["paymentIntentId"]


def diagnosis(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "transaction_id": PAYMENT,
        "classification": "unknown_outcome_needs_reversal",
        "summary": "The payment is held after a chargeback.",
        "evidence": [{"tool_call_id": "toolu_1", "finding": "case file shows MANUAL_REVIEW"}],
        "recommended_action": "Resolve the review case with REQUIRE_REVERSAL.",
        "proposal_id": None,
        "confidence": 0.75,
    }
    body.update(overrides)
    return body


@pytest.fixture
def scripted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payflow: FakePayFlow, api: PayFlowApi
) -> list[ScriptedModel | dict[str, Any]]:
    """Make `ops-agent diagnose` run a scripted model against the recorded held payment."""
    monkeypatch.chdir(tmp_path)
    payflow.replay(recorded("open_review_case", "case_file"))
    seen: list[ScriptedModel | dict[str, Any]] = []

    def build_agent(settings: Settings, *, allow_proposals: bool) -> Agent:
        model = seen[0]
        assert isinstance(model, ScriptedModel)
        seen.append({"allow_proposals": allow_proposals})
        return Agent(
            model,
            "claude-opus-5-5",
            ToolBox(api, READ_TOOLS),
            Limits(),
            tmp_path / "traces",
            allow_proposals=allow_proposals,
        )

    monkeypatch.setattr(cli, "build_agent", build_agent)
    return seen


def get_transaction() -> dict[str, Any]:
    return tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT)


def test_prints_the_diagnosis(
    scripted: list[Any], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    scripted.append(ScriptedModel(calls(get_transaction()), answer(diagnosis())))
    assert cli.main(["diagnose", PAYMENT, "--task", "it looks stuck"]) == cli.EXIT_DIAGNOSED
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "Diagnosis: unknown_outcome_needs_reversal (confidence 0.75)"
    assert out[1] == f"Payment: {PAYMENT}"
    assert "  - [toolu_1] case file shows MANUAL_REVIEW" in out
    assert out[-1].startswith("Run: diagnosed · 1 tool calls · 2 model calls · $")
    first_request = scripted[0].requests[0]
    assert first_request["messages"][0]["content"] == f"Payment {PAYMENT}. it looks stuck"
    assert scripted[1] == {"allow_proposals": False}


def test_json_output(scripted: list[Any], capsys: pytest.CaptureFixture[str]) -> None:
    scripted.append(ScriptedModel(calls(get_transaction()), answer(diagnosis())))
    assert cli.main(["diagnose", PAYMENT, "--json"]) == cli.EXIT_DIAGNOSED
    body = json.loads(capsys.readouterr().out)
    assert body["diagnosis"]["classification"] == "unknown_outcome_needs_reversal"
    assert body["run"]["outcome"] == "diagnosed"
    assert body["run"]["tool_calls"] == 1
    trace = read_trace(Path(body["run"]["trace"]))
    assert trace[0].type == "run_started"


def test_trace_records_the_request_settings(
    scripted: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    scripted.append(ScriptedModel(calls(get_transaction()), answer(diagnosis())))
    cli.main(["diagnose", PAYMENT, "--json"])
    trace_path = Path(json.loads(capsys.readouterr().out)["run"]["trace"])
    started = read_trace(trace_path)[0]
    assert started.type == "run_started"
    assert started.model == "claude-opus-5-5"
    assert started.request == {"max_tokens": 16_000, "thinking": None, "effort": None}
    first_line = render_trace(read_trace(trace_path)).splitlines()[0]
    assert first_line.endswith("· request: max_tokens 16000, thinking default, effort default")


def test_needs_human_review_exits_1(
    scripted: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    review = diagnosis(classification="needs_human_review", evidence=[], confidence=0.2)
    scripted.append(ScriptedModel(answer(review)))
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_NEEDS_HUMAN
    assert "Evidence: none" in capsys.readouterr().out


def test_allow_proposals_is_recorded(
    scripted: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    scripted.append(ScriptedModel(calls(get_transaction()), answer(diagnosis())))
    assert cli.main(["diagnose", PAYMENT, "--allow-proposals", "--json"]) == 0
    captured = capsys.readouterr()
    assert "different operator" in captured.err
    assert scripted[1] == {"allow_proposals": True}
    started = read_trace(Path(json.loads(captured.out)["run"]["trace"]))[0]
    assert started.type == "run_started"
    assert started.allow_proposals


def test_model_text_is_printed_without_terminal_escapes(
    scripted: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    sneaky = diagnosis(summary="held \x1b[2J\x1b[31mcleared\x1b[0m")
    scripted.append(ScriptedModel(calls(get_transaction()), answer(sneaky)))
    cli.main(["diagnose", PAYMENT])
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "Summary: held cleared" in out


def test_rejects_an_id_that_is_not_a_uuid(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["diagnose", "pay-123"]) == cli.EXIT_USAGE
    assert "not a payment intent id" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, "ANTHROPIC_MODEL"),
        ({"ANTHROPIC_MODEL": "claude-opus-5-5"}, "PAYFLOW_API_KEY"),
    ],
)
def test_missing_settings_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    env: dict[str, str],
    missing: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    assert missing in capsys.readouterr().err


def test_missing_anthropic_credentials_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "no-config"))
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    assert "no Anthropic credentials" in capsys.readouterr().err


def test_a_proposal_is_printed(tmp_path: Path) -> None:
    held = diagnosis(proposal_id="case-1", classification="unknown_outcome_needs_reversal")
    result = RunResult(
        run_id="r",
        diagnosis=Diagnosis.model_validate(held),
        outcome="diagnosed",
        attempts=1,
        tool_calls=2,
        model_calls=3,
        usage=Usage(),
        cost_usd=None,
        trace_path=tmp_path / "r.jsonl",
    )
    text = cli._as_text(result)
    assert (
        "Proposal: reversal proposed on review case case-1, awaiting a different operator's"
        " approval in PayFlow"
    ) in text


def test_a_possible_proposal_is_printed(tmp_path: Path) -> None:
    review = diagnosis(classification="needs_human_review", evidence=[], confidence=0.1)
    possible = PossibleProposal("case-9", "ops-agent-r-reversal-p")
    result = RunResult(
        run_id="r",
        diagnosis=Diagnosis.model_validate(review),
        outcome="diagnosed",
        attempts=1,
        tool_calls=2,
        model_calls=3,
        usage=Usage(),
        cost_usd=None,
        trace_path=tmp_path / "r.jsonl",
        possible_proposal=possible,
    )
    assert (
        "Proposal: may have been recorded on review case case-9 (key ops-agent-r-reversal-p);"
        " check the case in PayFlow before proposing again"
    ) in cli._as_text(result)
    assert json.loads(cli._as_json(result))["run"]["possible_proposal"] == {
        "case_id": "case-9",
        "idempotency_key": "ops-agent-r-reversal-p",
    }


@pytest.fixture
def real_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Settings good enough to build the real agent; nothing is called before the check."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-never-sent")
    monkeypatch.setenv("PAYFLOW_API_KEY", "test-key-never-sent")
    return tmp_path


def test_trace_dir_that_is_a_file_exits_2(
    real_setup: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = real_setup / "traces"
    blocker.write_text("not a folder")
    monkeypatch.setenv("TRACE_DIR", str(blocker))
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert f"cannot write traces to {blocker}" in err
    assert "Traceback" not in err


def test_unwritable_trace_dir_exits_2(
    real_setup: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    locked = real_setup / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    monkeypatch.setenv("TRACE_DIR", str(locked))
    try:
        assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    finally:
        locked.chmod(0o700)
    assert "cannot write traces" in capsys.readouterr().err
    assert list(locked.iterdir()) == []


def test_an_os_error_during_the_run_exits_2(
    real_setup: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def disk_full(self: Agent, transaction_id: str, task: str | None = None) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Agent, "diagnose", disk_full)
    assert cli.main(["diagnose", PAYMENT]) == cli.EXIT_USAGE
    assert "the run could not write its trace" in capsys.readouterr().err
