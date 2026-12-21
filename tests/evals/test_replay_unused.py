"""A replay that leaves recorded answers unused ran another path, so it's a replay error."""

from pathlib import Path

import pytest

from payflow_ops_agent.evals.cassette import Cassette
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import PlannedRun, planned_runs, replay_run

ROOT = Path(__file__).parents[2]
NAME = "dev-stuck-outbox--proposals-on.json"


def stuck_outbox() -> tuple[PlannedRun, Cassette]:
    golden = load_golden(ROOT / "evals" / "golden.yaml")
    [run] = [r for r in planned_runs(golden) if r.cassette == NAME]
    return run, Cassette.load(ROOT / "evals" / "recordings" / NAME)


def test_the_committed_cassette_replays_with_nothing_left(tmp_path: Path) -> None:
    run, cassette = stuck_outbox()
    assert replay_run(run, cassette, tmp_path).status == "scored"


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("model_exchanges", "model call"),
        ("http_exchanges", "PayFlow exchange"),
        ("runbook_searches", "runbook search"),
    ],
)
def test_one_extra_recorded_answer_is_a_replay_error(tmp_path: Path, field: str, kind: str) -> None:
    run, cassette = stuck_outbox()
    recorded = getattr(cassette, field)
    extra = cassette.model_copy(update={field: [*recorded, recorded[-1]]})
    score = replay_run(run, extra, tmp_path)
    assert score.status == "replay_error"
    assert score.error == f"{NAME} left 1 recorded answer unused: 1 {kind}"


def test_the_error_counts_every_kind_left(tmp_path: Path) -> None:
    run, cassette = stuck_outbox()
    # With the retry off, the run ends at its first answer: the ask and its search go unused.
    retry_off = cassette.model_copy(update={"runbook_step_retry": False})
    score = replay_run(run, retry_off, tmp_path)
    assert score.error == f"{NAME} left 3 recorded answers unused: 2 model calls, 1 runbook search"
