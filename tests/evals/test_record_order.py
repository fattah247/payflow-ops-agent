"""Recording runs a scenario's proposals-off run before its proposals-on run."""

from pathlib import Path
from typing import Any

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import RecordedRun, planned_runs

from .scripted_runs import GOLDEN


def test_proposals_off_comes_first_for_every_scenario() -> None:
    golden = load_golden(GOLDEN)
    order = [(run.scenario.id, run.allow_proposals) for run in planned_runs(golden)]
    both = [s.id for s in golden.scenarios if set(s.runs) == {True, False}]
    # golden.yaml lists dev-unknown-outcome as [true, false]: the order must not follow the file.
    assert "dev-unknown-outcome" in both
    for scenario_id in both:
        assert order.index((scenario_id, False)) < order.index((scenario_id, True))


def recorded_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str
) -> list[tuple[str, bool]]:
    seen: list[tuple[str, bool]] = []

    def record_run(run: Any, *args: Any) -> RecordedRun:
        seen.append((run.scenario.id, run.allow_proposals))
        return RecordedRun(cassette=None, cost_usd=0.01)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "record_run", record_run)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    argv = [
        "eval",
        "--record",
        "--max-spend-usd",
        "100",
        "--golden",
        str(GOLDEN),
        "--cassettes",
        str(tmp_path),
        *extra,
    ]
    assert cli.main(argv) == cli.EXIT_DIAGNOSED
    return seen


def test_record_one_scenario_reads_before_it_proposes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = recorded_order(monkeypatch, tmp_path, "--scenario", "dev-unknown-outcome")
    assert seen == [("dev-unknown-outcome", False), ("dev-unknown-outcome", True)]


def test_record_everything_reads_before_it_proposes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = recorded_order(monkeypatch, tmp_path)
    assert len(seen) == len(planned_runs(load_golden(GOLDEN)))
    for scenario_id in {scenario_id for scenario_id, allow in seen if not allow}:
        if (scenario_id, True) in seen:
            assert seen.index((scenario_id, False)) < seen.index((scenario_id, True))
