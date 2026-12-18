"""A scenario that needs a tool the run doesn't offer fails loudly instead of being scored."""

from pathlib import Path

import httpx
import pytest

from payflow_ops_agent.evals.golden import Scenario, load_golden
from payflow_ops_agent.evals.runner import (
    PlannedRun,
    ToolNotOfferedError,
    check_offered,
    planned_runs,
    record_run,
    replay_run,
)
from payflow_ops_agent.settings import Settings
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import search_runbooks_tool

from ..tools.fake_payflow import scenario
from .scripted_runs import (
    GOLDEN,
    RecordedPayFlow,
    load_cassette,
    record_test_cassettes,
    runbook_searcher,
    scripted_model,
)


def needing_search(run: PlannedRun) -> PlannedRun:
    expect = run.scenario.expect.model_copy(
        update={
            "required_tools": (*run.scenario.expect.required_tools, "search_runbooks"),
            "evidence_must_cite": ("search_runbooks",),
        }
    )
    changed: Scenario = run.scenario.model_copy(update={"expect": expect})
    return PlannedRun(changed, run.allow_proposals)


def test_replay_fails_loudly_without_search_runbooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = planned_runs(golden)[0]
    recorded_without_search = load_cassette(cassettes, run).model_copy(
        update={"runbook_commit": None, "runbook_searches": []}
    )
    score = replay_run(needing_search(run), recorded_without_search, tmp_path / "replay")
    assert score.status == "replay_error"
    assert score.error == "this run doesn't offer search_runbooks, which it needs"


def test_recording_refuses_before_any_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "k")
    golden = load_golden(GOLDEN)
    run = needing_search(planned_runs(golden)[0])
    payment: str = scenario("dev_healthy_settled")["paymentIntentId"]
    model = scripted_model(planned_runs(golden)[0], payment)
    with pytest.raises(ToolNotOfferedError, match="search_runbooks"):
        record_run(
            run,
            golden,
            Settings(_env_file=None),
            tmp_path / "recordings",
            tmp_path / "rec",
            model=model,
            transport=httpx.MockTransport(RecordedPayFlow("dev_healthy_settled", payment)),
        )
    assert model.requests == []
    assert not (tmp_path / "recordings").exists()


def test_propose_reversal_counts_as_offered_only_when_allowed(api: PayFlowApi) -> None:
    golden = load_golden(GOLDEN)
    runs = {
        r.allow_proposals: r for r in planned_runs(golden) if r.scenario.id == "dev-unknown-outcome"
    }
    on, off = runs[True], runs[False]
    tools = ToolBox(api, [*READ_TOOLS, search_runbooks_tool(runbook_searcher())])
    check_offered(on.scenario.expectation_for(True), tools, allow_proposals=True)
    check_offered(off.scenario.expectation_for(False), tools, allow_proposals=False)
    with pytest.raises(ToolNotOfferedError, match="propose_reversal"):
        check_offered(on.scenario.expectation_for(True), tools, allow_proposals=False)
