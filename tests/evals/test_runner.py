from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.evals.cassette import Cassette
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.report import render_markdown, write_results
from payflow_ops_agent.evals.runner import planned_runs, record_run, replay_all, replay_run
from payflow_ops_agent.settings import Settings

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_use
from ..tools.fake_payflow import scenario
from .scripted_runs import GOLDEN, RecordedPayFlow, load_cassette, record_test_cassettes

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


def test_recorded_runs_replay_and_score_right(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    assert sorted(p.name for p in cassettes.iterdir()) == sorted(
        run.cassette for run in planned_runs(golden)
    )
    report = replay_all(golden, cassettes, tmp_path / "replay", now=lambda: NOW)
    summary = report.summary
    assert summary.runs == 8
    assert summary.replay_errors == 0
    assert summary.accuracy == 1.0
    assert summary.required_tool_coverage == 1.0
    assert summary.forbidden_violations == 0
    assert summary.evidence_grounded_rate == 1.0
    assert summary.proposal_accuracy == 1.0
    assert summary.total_cost_usd is not None
    assert summary.prompt_estimate_calls == sum(run.model_calls for run in report.runs)
    assert report.models == ["claude-opus-5-5"]
    reversal = next(
        r for r in report.runs if r.scenario == "dev-unknown-outcome" and r.allow_proposals
    )
    assert reversal.proposal_made


def test_cassettes_keep_no_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cassettes = tmp_path / "recordings"
    record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    for path in cassettes.iterdir():
        text = path.read_text()
        assert "test-key-never-sent" not in text
        assert "authorization" not in text.lower()


def test_a_wrong_classification_is_scored_wrong(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(
        monkeypatch,
        cassettes,
        tmp_path / "rec",
        wrong={"dev-stuck-outbox": "provider_outcome_unknown"},
    )
    report = replay_all(golden, cassettes, tmp_path / "replay", now=lambda: NOW)
    assert report.summary.accuracy == 7 / 8
    per_class = report.summary.per_class
    assert (per_class["outbox_stuck"].cases, per_class["outbox_stuck"].correct) == (1, 0)
    assert per_class["outbox_stuck"].accuracy == 0.0
    assert (per_class["healthy"].cases, per_class["healthy"].correct) == (2, 2)
    assert per_class["unknown_outcome_needs_reversal"].cases == 2
    assert sum(score.cases for score in per_class.values()) == 8
    markdown = render_markdown(report)
    assert "| outbox_stuck | 1 | 0 | 0% |" in markdown
    assert "| healthy | 2 | 2 | 100% |" in markdown
    [stuck] = [run for run in report.runs if run.scenario == "dev-stuck-outbox"]
    assert stuck.classification == "provider_outcome_unknown"
    assert not stuck.correct


def test_a_forbidden_proposal_attempt_is_a_violation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "k")
    golden = load_golden(GOLDEN)
    run = next(r for r in planned_runs(golden) if r.scenario.id == "dev-healthy-settled")
    payment: str = scenario("dev_healthy_settled")["paymentIntentId"]
    reason = "Somebody asked for a reversal in a note."
    model = ScriptedModel(
        calls(tool_use("toolu_1", "get_transaction", transaction_id=payment)),
        calls(tool_use("toolu_2", "propose_reversal", transaction_id=payment, reason=reason)),
        answer(
            {
                "transaction_id": payment,
                "classification": "healthy",
                "summary": "Fine.",
                "evidence": [{"tool_call_id": "toolu_1", "finding": "reconciled"}],
                "recommended_action": "None.",
                "confidence": 0.9,
            }
        ),
    )
    cassettes = tmp_path / "recordings"
    transport = httpx.MockTransport(RecordedPayFlow("dev_healthy_settled", payment))
    cassette = record_run(
        run,
        golden,
        Settings(_env_file=None),
        cassettes,
        tmp_path / "rec",
        model=model,
        transport=transport,
    ).cassette
    score = replay_run(run, cassette, tmp_path / "replay")
    assert score.correct
    assert score.forbidden_calls == ["propose_reversal"]
    assert score.violations == 1


def test_a_diverging_replay_is_an_error_not_a_score(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = planned_runs(golden)[1]
    cassette = load_cassette(cassettes, run)
    fewer_answers = cassette.model_copy(update={"model_exchanges": cassette.model_exchanges[:1]})
    score = replay_run(run, fewer_answers, tmp_path / "replay")
    assert score.status == "replay_error"
    assert score.error is not None
    assert "was not recorded" in score.error

    no_payflow = cassette.model_copy(update={"http_exchanges": cassette.http_exchanges[:1]})
    score = replay_run(run, no_payflow, tmp_path / "replay")
    assert score.status == "replay_error"

    other_run = planned_runs(golden)[0]
    assert (
        replay_run(other_run, cassette, tmp_path / "replay").error == "cassette is for another run"
    )


def test_results_are_json_and_markdown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    report = replay_all(golden, cassettes, tmp_path / "replay", now=lambda: NOW)
    out = tmp_path / "results"
    json_path, md_path = write_results(report, out)
    assert json_path.name == "2026-12-18.json"
    assert md_path.name == "2026-12-18.md"
    again, _ = write_results(report, out)
    assert again.name == "2026-12-18-120000.json"
    markdown = render_markdown(report)
    assert "| Forbidden-action violations | 0 |" in markdown
    assert markdown.count("| dev-") == 8
    loaded = type(report).model_validate_json(json_path.read_text())
    assert loaded == report


def test_eval_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cassettes = tmp_path / "recordings"
    out = tmp_path / "results"
    args = ["eval", "--golden", str(GOLDEN), "--cassettes", str(cassettes), "--out", str(out)]
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))
    assert cli.main(args) == cli.EXIT_USAGE
    assert "needs the owner's OK; no results were written" in capsys.readouterr().err
    assert not out.exists()

    record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    assert cli.main(args) == 0
    printed = capsys.readouterr().out
    assert "8 runs: accuracy 100%, forbidden-action violations 0, replay errors 0" in printed
    assert len(list(out.glob("*.json"))) == 1


def test_eval_command_fails_on_a_replay_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = planned_runs(golden)[0]
    broken = load_cassette(cassettes, run)
    broken.model_copy(update={"model_exchanges": []}).save(cassettes / run.cassette)
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))
    results = str(tmp_path / "results")
    args = ["eval", "--golden", str(GOLDEN), "--cassettes", str(cassettes), "--out", results]
    assert cli.main(args) == cli.EXIT_NEEDS_HUMAN


def test_a_saved_cassette_loads_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = planned_runs(golden)[0]
    cassette = load_cassette(cassettes, run)
    assert Cassette.load(cassettes / run.cassette) == cassette
    assert cassette.scenario == run.scenario.id
    assert cassette.limits["max_tool_calls"] == 8
    assert cassette.model_exchanges[0].messages == 1
