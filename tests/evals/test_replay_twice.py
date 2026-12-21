"""Replaying the same recordings twice into one trace folder gives the same report."""

from datetime import UTC, datetime
from pathlib import Path

from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import replay_all
from payflow_ops_agent.tracing import TraceRecorder, read_trace

ROOT = Path(__file__).parents[2]


def test_two_replays_give_identical_metrics(tmp_path: Path) -> None:
    golden = load_golden(ROOT / "evals" / "golden.yaml")
    recordings = ROOT / "evals" / "recordings"
    first = replay_all(golden, recordings, tmp_path, now=lambda: datetime.now(UTC))
    second = replay_all(golden, recordings, tmp_path, now=lambda: datetime.now(UTC))
    assert second.summary == first.summary
    assert second.runs == first.runs
    for trace in tmp_path.glob("*.jsonl"):
        types = [event.type for event in read_trace(trace)]
        assert types.count("run_started") == 1, trace.name


def test_a_run_id_used_again_starts_a_fresh_trace(tmp_path: Path) -> None:
    for outcome in ("first", "second"):
        with TraceRecorder(tmp_path, run_id="same") as trace:
            trace.run_finished(outcome=outcome, latency_ms=1)
    [event] = read_trace(tmp_path / "same.jsonl")
    assert event.type == "run_finished"
    assert event.outcome == "second"
