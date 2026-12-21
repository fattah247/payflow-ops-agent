"""The runbook-step retry is on for live runs, and #43's recordings replay as they ran."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.evals.cassette import Cassette
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import planned_runs, replay_all
from payflow_ops_agent.settings import Settings

from .scripted_runs import load_cassette, record_test_cassettes

ROOT = Path(__file__).parents[2]
# Prompt estimates are left out: FIX-PROMPT-ESTIMATE changes them on purpose.
ESTIMATE_FIELDS = {"prompt_estimates", "prompt_estimate_calls", "prompt_underestimates"}


def without_estimates(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in ESTIMATE_FIELDS}


def test_the_26_live_recordings_replay_to_identical_results(tmp_path: Path) -> None:
    golden = load_golden(ROOT / "evals" / "golden.yaml")
    report = replay_all(
        golden, ROOT / "evals" / "recordings", tmp_path, now=lambda: datetime.now(UTC)
    )
    recorded = json.loads((ROOT / "evals" / "results" / "2026-12-20.json").read_text())
    replayed = report.model_dump(mode="json")
    assert len(replayed["runs"]) == 26
    assert [without_estimates(r) for r in replayed["runs"]] == [
        without_estimates(r) for r in recorded["runs"]
    ]
    assert without_estimates(replayed["summary"]) == without_estimates(recorded["summary"])


def test_a_cassette_without_the_field_replays_with_the_retry_off() -> None:
    raw = json.loads(
        (ROOT / "evals" / "recordings" / "dev-stuck-outbox--proposals-on.json").read_text()
    )
    assert "runbook_step_retry" not in raw
    assert Cassette.model_validate(raw).runbook_step_retry is False


def test_new_recordings_write_the_retry_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    for run in planned_runs(golden):
        assert load_cassette(cassettes, run).runbook_step_retry is True


def test_the_cli_and_api_agent_has_the_retry_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-used")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "agent-key")
    for allow_proposals in (False, True):
        agent = cli.build_agent(Settings(), allow_proposals=allow_proposals)
        assert agent.runbook_step_retry is True
