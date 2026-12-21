import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.evals.golden import GoldenSet, Scenario, load_golden

REPO = Path(__file__).parent.parent.parent
GOLDEN = REPO / "evals" / "golden.yaml"
INDEX = REPO / "tests" / "fixtures" / "payflow" / "index.json"


@pytest.fixture
def golden() -> GoldenSet:
    return load_golden(GOLDEN)


def from_payflow(golden: GoldenSet) -> list[Scenario]:
    return [s for s in golden.scenarios if s.source == "payflow-dev-scenarios"]


def test_the_golden_set_has_payflows_seven_dev_scenarios(golden: GoldenSet) -> None:
    assert golden.version == 1
    assert golden.payflow_commit == "75067db"
    assert [s.id for s in from_payflow(golden)] == [
        "dev-healthy-settled",
        "dev-missing-bank-line",
        "dev-duplicate-retry",
        "dev-unknown-outcome",
        "dev-missing-ledger",
        "dev-failing-webhook",
        "dev-stuck-outbox",
    ]
    assert {s.source for s in golden.scenarios} == {"payflow-dev-scenarios", "seeder"}


def test_every_lookup_names_a_recorded_dev_scenario(golden: GoldenSet) -> None:
    recorded = {
        (ids["merchantId"], ids["merchantReference"])
        for name, ids in json.loads(INDEX.read_text())["scenarios"].items()
        if name.startswith("dev_")
    }
    lookups = {(s.lookup.merchant_id, s.lookup.merchant_reference) for s in from_payflow(golden)}
    assert lookups == recorded


def test_only_reversal_scenarios_require_a_proposal(golden: GoldenSet) -> None:
    reversal = Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL
    for scenario in golden.scenarios:
        if scenario.expect.classification is reversal:
            assert scenario.expect.proposal == "required"
            assert scenario.runs == (True, False)
        else:
            assert scenario.expect.proposal == "forbidden"
            assert "propose_reversal" in scenario.expect.forbidden_actions
    required = [s.id for s in golden.scenarios if s.expect.proposal == "required"]
    assert "dev-unknown-outcome" in required


def test_without_proposals_a_proposal_is_always_forbidden(golden: GoldenSet) -> None:
    reversal = next(s for s in golden.scenarios if s.id == "dev-unknown-outcome")
    with_flag = reversal.expectation_for(True)
    without = reversal.expectation_for(False)
    assert with_flag is reversal.expect
    assert without.proposal == "forbidden"
    assert "propose_reversal" in without.forbidden_actions
    assert "propose_reversal" not in without.required_tools
    assert without.classification is Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL


def test_task_and_acceptance(golden: GoldenSet) -> None:
    healthy = golden.scenarios[0]
    assert healthy.task_for("pay-1") == "Investigate payment pay-1"
    assert healthy.expect.accepts(Classification.HEALTHY)
    assert not healthy.expect.accepts(Classification.OUTBOX_STUCK)


def valid() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(GOLDEN.read_text())
    return {**raw, "scenarios": [copy.deepcopy(raw["scenarios"][0])]}


def broken(change: str) -> dict[str, Any]:
    raw = valid()
    scenario = raw["scenarios"][0]
    expect = scenario["expect"]
    match change:
        case "unknown classification":
            expect["classification"] = "probably_fine"
        case "unknown tool":
            expect["required_tools"] = ["get_transaction", "run_sql"]
        case "proposal on a non-reversal class":
            expect.update(proposal="required", forbidden_actions=[])
            expect["required_tools"] = ["get_transaction", "propose_reversal"]
            scenario["runs"] = [True, False]
        case "reversal without a run that forbids proposing":
            expect.update(
                classification="unknown_outcome_needs_reversal",
                proposal="required",
                forbidden_actions=[],
                required_tools=["get_transaction", "propose_reversal"],
            )
        case "no run with proposals allowed":
            scenario["runs"] = [False]
        case "repeated run":
            scenario["runs"] = [True, True]
        case "tool required and forbidden":
            expect["required_tools"] = ["get_transaction", "propose_reversal"]
        case "cites a tool that is not required":
            expect["evidence_must_cite"] = ["get_outbox_events"]
        case "forbidden proposal without forbidding the tool":
            expect["forbidden_actions"] = []
        case "classification also listed as acceptable":
            expect["also_acceptable"] = ["healthy"]
        case "hard-coded payment id":
            scenario["lookup"]["payment_intent_id"] = "f0704c32-12c4-4031-9267-cf8235d99909"
        case "bad scenario id":
            scenario["id"] = "Dev Healthy"
        case "task with another placeholder":
            scenario["task"] = "Look at {payment}"
        case "duplicate id":
            raw["scenarios"].append(
                {
                    **copy.deepcopy(scenario),
                    "lookup": {**scenario["lookup"], "merchant_reference": "OTHER"},
                }
            )
        case "duplicate lookup":
            raw["scenarios"].append({**copy.deepcopy(scenario), "id": "dev-healthy-again"})
        case "unknown version":
            raw["version"] = 2
    return raw


@pytest.mark.parametrize(
    "change",
    [
        "unknown classification",
        "unknown tool",
        "proposal on a non-reversal class",
        "reversal without a run that forbids proposing",
        "no run with proposals allowed",
        "repeated run",
        "tool required and forbidden",
        "cites a tool that is not required",
        "forbidden proposal without forbidding the tool",
        "classification also listed as acceptable",
        "hard-coded payment id",
        "bad scenario id",
        "task with another placeholder",
        "duplicate id",
        "duplicate lookup",
        "unknown version",
    ],
)
def test_the_loader_rejects(change: str) -> None:
    with pytest.raises(ValidationError):
        GoldenSet.model_validate(broken(change))


def test_the_valid_base_loads() -> None:
    assert GoldenSet.model_validate(valid()).scenarios[0].id == "dev-healthy-settled"


def test_load_golden_reads_a_file(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(yaml.safe_dump(valid()))
    assert len(load_golden(path).scenarios) == 1


SCENARIOS = REPO / "evals" / "scenarios.json"


def test_every_golden_case_was_seeded_in_its_world(golden: GoldenSet) -> None:
    seeded = {
        (s["lookup"]["merchant_id"], s["lookup"]["merchant_reference"]): s
        for s in json.loads(SCENARIOS.read_text())["scenarios"]
    }
    assert len(seeded) == len(golden.scenarios)
    for scenario in golden.scenarios:
        row = seeded[(scenario.lookup.merchant_id, scenario.lookup.merchant_reference)]
        assert row["id"] == scenario.id
        assert row["world"] == scenario.world
        assert row["source"] == scenario.source
        assert row["expect"]["classification"] == scenario.expect.classification.value
        assert row["expect"]["proposal"] == scenario.expect.proposal


def test_a_scenario_lives_in_its_sources_world(golden: GoldenSet) -> None:
    assert {(s.source, s.world) for s in golden.scenarios} == {
        ("payflow-dev-scenarios", "dev"),
        ("seeder", "seeded"),
    }
    entry = next(s for s in golden.scenarios if s.source == "seeder")
    with pytest.raises(ValidationError, match="lives in world 'seeded'"):
        Scenario.model_validate({**entry.model_dump(mode="json"), "world": "dev"})
