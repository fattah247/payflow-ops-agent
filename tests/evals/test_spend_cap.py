"""A paid recording never starts without a spend cap, and stops before it could pass it."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.agent import Agent
from payflow_ops_agent.evals import runner
from payflow_ops_agent.evals.cassette import Cassette
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import RecordedRun, planned_runs, record_run, replay_run

from ..tools.fake_payflow import scenario
from .scripted_runs import GOLDEN, SCRIPT, RecordedPayFlow, runbook_searcher, scripted_model

REPO = Path(__file__).parents[2]
RUNS = len(planned_runs(load_golden(GOLDEN)))


def scripted_record_run(
    run: Any, golden: Any, settings: Any, cassettes: Path, trace_dir: Path
) -> RecordedRun:
    """The real recorder, with the scripted model and recorded PayFlow instead of live ones."""
    folder, _ = SCRIPT[run.scenario.id]
    payment: str = scenario(folder)["paymentIntentId"]
    return record_run(
        run,
        golden,
        settings,
        cassettes,
        trace_dir,
        model=scripted_model(run, payment),
        transport=httpx.MockTransport(RecordedPayFlow(folder, payment)),
        searcher=runbook_searcher(),
    )


def record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *flags: str,
    budget: str = "1.0",
    model: str = "claude-opus-5-5",
    recorder: Any = scripted_record_run,
) -> int:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", model)
    monkeypatch.setenv("PAYFLOW_API_KEY", "test-key-never-sent")
    monkeypatch.setenv("AGENT_MAX_COST_USD", budget)
    monkeypatch.setattr(cli, "record_run", recorder)
    argv = ["eval", "--record", "--golden", str(GOLDEN), "--cassettes", "recordings", *flags]
    return cli.main(argv)


def recorded(tmp_path: Path) -> int:
    return len(list((tmp_path / "recordings").glob("*.json")))


def trace_cost(tmp_path: Path) -> float:
    events = [
        json.loads(line)
        for trace in (tmp_path / "traces" / "evals").glob("*.jsonl")
        for line in trace.read_text().splitlines()
    ]
    return sum(e["cost_usd"] for e in events if e["type"] == "model_call")


def test_under_the_cap_every_run_is_recorded_and_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert record(monkeypatch, tmp_path, "--max-spend-usd", "100") == cli.EXIT_DIAGNOSED
    assert recorded(tmp_path) == RUNS
    # The total comes from each run's result: the same numbers its trace holds.
    assert f"for ${trace_cost(tmp_path):.4f}" in capsys.readouterr().err


def test_a_run_whose_budget_could_pass_the_cap_never_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The first run fits ($0 + $1.00 budget); after it, any spend + $1.00 passes $1.0001.
    assert record(monkeypatch, tmp_path, "--max-spend-usd", "1.0001") == cli.EXIT_NEEDS_HUMAN
    assert recorded(tmp_path) == 1
    assert "one more run could pass $1.00" in capsys.readouterr().err


def test_spend_past_the_cap_stops_before_the_next_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[str] = []

    def costly(run: Any, *args: Any) -> RecordedRun:
        started.append(run.cassette)
        return RecordedRun(cassette=None, cost_usd=0.6)  # type: ignore[arg-type]

    code = record(monkeypatch, tmp_path, "--max-spend-usd", "1.0", budget="0.1", recorder=costly)
    assert code == cli.EXIT_NEEDS_HUMAN
    assert len(started) == 2
    assert "the spend passed $1.00" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "model", "message"),
    [
        ((), "claude-opus-5-5", "--record needs --max-spend-usd"),
        (("--max-spend-usd", "0"), "claude-opus-5-5", "finite number of dollars above 0"),
        (("--max-spend-usd", "nan"), "claude-opus-5-5", "finite number of dollars above 0"),
        (("--max-spend-usd", "inf"), "claude-opus-5-5", "finite number of dollars above 0"),
        (("--max-spend-usd", "5"), "a-model-with-no-price", "isn't in the price table"),
    ],
)
def test_a_recording_that_cannot_be_capped_is_refused_before_any_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    model: str,
    message: str,
) -> None:
    started: list[str] = []

    def never(run: Any, *args: Any) -> RecordedRun:
        started.append(run.cassette)
        raise AssertionError("no run may start")

    assert record(monkeypatch, tmp_path, *flags, model=model, recorder=never) == cli.EXIT_USAGE
    assert started == []
    assert message in capsys.readouterr().err


def test_a_cap_without_record_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["eval", "--golden", str(GOLDEN), "--max-spend-usd", "5"]) == cli.EXIT_USAGE
    assert "only applies with --record" in capsys.readouterr().err


def test_the_runner_replays_a_cassette_without_the_field_with_the_retry_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # dev-stuck-outbox's recorded run was asked for the runbook step once.
    raw = json.loads(
        (REPO / "evals" / "recordings" / "dev-stuck-outbox--proposals-on.json").read_text()
    )
    assert raw.pop("runbook_step_retry") is True
    seen: list[bool] = []

    def agent(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["runbook_step_retry"])
        return Agent(*args, **kwargs)

    monkeypatch.setattr(runner, "Agent", agent)
    golden = load_golden(REPO / "evals" / "golden.yaml")
    [run] = [r for r in planned_runs(golden) if r.cassette == "dev-stuck-outbox--proposals-on.json"]
    score = replay_run(run, Cassette.model_validate(raw), tmp_path)
    assert seen == [False]
    # Without the ask, the run ends at its first answer, before the recorded search.
    assert score.status == "replay_error"
    assert score.error is not None
    assert "unused: 2 model calls, 1 runbook search" in score.error


@pytest.mark.parametrize(
    ("error", "code"),
    [(LookupError("no payment for that lookup"), 2), (RuntimeError("boom"), None)],
)
def test_an_error_mid_recording_reports_the_spend_so_far(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    code: int | None,
) -> None:
    started: list[str] = []

    def fails_second(run: Any, *args: Any) -> RecordedRun:
        started.append(run.cassette)
        if len(started) == 2:
            raise error
        return RecordedRun(cassette=None, cost_usd=0.25)  # type: ignore[arg-type]

    if code is None:
        with pytest.raises(RuntimeError, match="boom"):
            record(monkeypatch, tmp_path, "--max-spend-usd", "10", recorder=fails_second)
    else:
        assert record(monkeypatch, tmp_path, "--max-spend-usd", "10", recorder=fails_second) == code
    assert "stopped recording at $0.2500" in capsys.readouterr().err
