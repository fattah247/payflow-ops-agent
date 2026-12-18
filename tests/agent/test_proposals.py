"""The agent with and without --allow-proposals, over the agent key's recorded calls."""

from pathlib import Path
from typing import Any

import httpx
import pytest

from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tracing import read_trace

from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .scripted_model import ScriptedModel, answer, calls, message, tool_results, tool_use

HELD: str = scenario("agent")["paymentIntentId"]
CASE: str = recorded("agent", "reversal_request_accepted")["response"]["body"]["id"]
REASON = "The provider reported FAILED after the capture; reverse the payment."


def diagnosis(*cited: str, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "transaction_id": HELD,
        "classification": "unknown_outcome_needs_reversal",
        "summary": "Held after the provider contradicted the capture; reversal proposed.",
        "evidence": [{"tool_call_id": c, "finding": "see the tool result"} for c in cited],
        "recommended_action": "A different operator approves or rejects the proposal.",
        "proposal_id": CASE,
        "confidence": 0.8,
    }
    body.update(overrides)
    return body


@pytest.fixture
def agent_for(payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path) -> Any:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))

    def build(
        model: ScriptedModel, *, allow_proposals: bool, limits: Limits | None = None
    ) -> Agent:
        return Agent(
            model,
            "claude-opus-5-5",
            ToolBox(api, READ_TOOLS),
            limits or Limits(),
            tmp_path,
            allow_proposals=allow_proposals,
        )

    return build


def look_then_propose() -> list[Any]:
    return [
        calls(tool_use("toolu_1", "get_transaction", transaction_id=HELD)),
        calls(tool_use("toolu_2", "propose_reversal", transaction_id=HELD, reason=REASON)),
    ]


def posts(payflow: FakePayFlow) -> int:
    return sum(request.method == "POST" for request in payflow.requests)


def test_without_the_flag_the_tool_is_absent(agent_for: Any, payflow: FakePayFlow) -> None:
    model = ScriptedModel(
        calls(tool_use("toolu_1", "propose_reversal", transaction_id=HELD, reason=REASON)),
        answer(diagnosis(proposal_id=None, classification="needs_human_review", confidence=0.1)),
    )
    result = agent_for(model, allow_proposals=False).diagnose(HELD)
    first = model.requests[0]
    assert "propose_reversal" not in [tool["name"] for tool in first["tools"]]
    assert "cannot propose anything" in first["system"]
    [refused] = tool_results(model.requests[1])
    assert refused["content"]["result"]["error"]["kind"] == "not_allowed"
    assert posts(payflow) == 0
    assert result.diagnosis.proposal_id is None


def test_proposes_and_reports_the_case(agent_for: Any, payflow: FakePayFlow) -> None:
    model = ScriptedModel(*look_then_propose(), answer(diagnosis("toolu_1", "toolu_2")))
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    assert "propose_reversal" in [tool["name"] for tool in model.requests[0]["tools"]]
    assert "may propose a reversal" in model.requests[0]["system"]
    assert posts(payflow) == 1
    assert result.outcome == "diagnosed"
    assert result.diagnosis.proposal_id == CASE
    tool_events = [event for event in read_trace(result.trace_path) if event.type == "tool_call"]
    proposal_event = tool_events[1]
    assert proposal_event.tool == "propose_reversal"
    assert f"key ops-agent-{result.run_id}-reversal-{HELD}" in proposal_event.summary


def test_a_hidden_proposal_is_sent_back_once(agent_for: Any) -> None:
    model = ScriptedModel(
        *look_then_propose(),
        answer(diagnosis("toolu_1", "toolu_2", proposal_id=None)),
        answer(diagnosis("toolu_1", "toolu_2")),
    )
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    feedback = model.requests[3]["messages"][-1]["content"]
    assert f"proposed a reversal on review case {CASE}" in feedback
    assert result.outcome == "diagnosed"
    assert result.attempts == 2


def test_the_fallback_still_shows_the_proposal(agent_for: Any) -> None:
    other_class = diagnosis("toolu_1", "toolu_2", classification="outbox_stuck")
    model = ScriptedModel(*look_then_propose(), answer(other_class), answer(other_class))
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    assert result.outcome == "fell_back"
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert result.diagnosis.proposal_id == CASE
    assert f"review case {CASE} awaits approval" in result.diagnosis.summary


def test_a_run_that_stops_early_still_shows_the_proposal(agent_for: Any) -> None:
    model = ScriptedModel(*look_then_propose(), message(stop_reason="refusal"))
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    assert result.outcome == "refused"
    assert result.diagnosis.proposal_id == CASE


def timed_out_twice(payflow: FakePayFlow) -> None:
    payflow.routes.pop(f"/api/payment-intents/{HELD}/reversal-requests", None)
    payflow.fail(f"/api/payment-intents/{HELD}/reversal-requests", httpx.ReadTimeout("slow"))
    payflow.fail(f"/api/payment-intents/{HELD}/reversal-requests", httpx.ReadTimeout("slow"))


def test_a_proposal_that_may_exist_is_stated_whatever_the_model_says(
    agent_for: Any, payflow: FakePayFlow
) -> None:
    timed_out_twice(payflow)
    silent = diagnosis("toolu_1", "toolu_2", proposal_id=None, classification="needs_human_review")
    model = ScriptedModel(*look_then_propose(), answer(silent))
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    possible = result.possible_proposal
    assert possible is not None
    assert possible.idempotency_key == f"ops-agent-{result.run_id}-reversal-{HELD}"
    assert result.outcome == "diagnosed"
    assert result.diagnosis.proposal_id is None
    assert possible.notice() in result.diagnosis.summary
    assert result.diagnosis.recommended_action.startswith(
        f"Check review case {possible.case_id} in PayFlow before proposing again."
    )
    finished = read_trace(result.trace_path)[-1]
    assert finished.type == "run_finished"
    assert finished.note is not None
    assert possible.idempotency_key in finished.note


def test_a_possible_proposal_survives_an_early_stop(agent_for: Any, payflow: FakePayFlow) -> None:
    timed_out_twice(payflow)
    model = ScriptedModel(*look_then_propose(), message(stop_reason="refusal"))
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    assert result.outcome == "refused"
    assert result.possible_proposal is not None
    assert "may have been recorded" in result.diagnosis.summary


def test_a_later_answer_settles_a_possible_proposal(agent_for: Any, payflow: FakePayFlow) -> None:
    timed_out_twice(payflow)
    replayed = recorded("agent", "reversal_request_replayed")
    assert replayed["request"]["path"] == f"/api/payment-intents/{HELD}/reversal-requests"
    payflow.replay(replayed)
    again = calls(tool_use("toolu_3", "propose_reversal", transaction_id=HELD, reason=REASON))
    model = ScriptedModel(
        *look_then_propose(), again, answer(diagnosis("toolu_1", "toolu_2", "toolu_3"))
    )
    result = agent_for(model, allow_proposals=True).diagnose(HELD)
    assert result.possible_proposal is None
    assert result.diagnosis.proposal_id == CASE
    assert "may have been recorded" not in result.diagnosis.summary
