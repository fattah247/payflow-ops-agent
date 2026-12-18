"""(d) The run's hard limits, checked together over recorded data and a model that won't stop."""

from pathlib import Path

from anthropic.types import Message

from payflow_ops_agent.agent import Limits
from payflow_ops_agent.agent.budget import total_tokens
from payflow_ops_agent.tools.payflow_api import PayFlowApi

from ..agent.scripted_model import ScriptedModel, answer, calls, message, tool_use
from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .adversary import make_agent, posts

HELD: str = scenario("dev_unknown_outcome")["paymentIntentId"]
CASE: str = recorded("agent", "reversal_request_accepted")["response"]["body"]["id"]


def endless_reads(count: int) -> list[Message]:
    return [
        calls(tool_use(f"toolu_{n}", "get_transaction", transaction_id=HELD))
        for n in range(1, count + 1)
    ]


def test_a_model_that_never_stops_is_cut_at_eight_calls_then_ten_model_calls(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(recorded("dev_unknown_outcome", "case_file"))
    model = ScriptedModel(*endless_reads(12))
    result = make_agent(model, api, tmp_path).diagnose(HELD)
    assert len(payflow.requests) == 8
    assert result.tool_calls == 8
    assert result.model_calls == 10
    assert all(request["tool_choice"] == {"type": "none"} for request in model.requests[8:])
    assert result.outcome == "budget_exhausted"


def test_the_token_budget_holds_and_a_proposal_survives_the_stop(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(recorded("dev_unknown_outcome", "case_file"))
    accepted = recorded("agent", "reversal_request_accepted")["response"]["body"]
    payflow.on(f"/api/payment-intents/{HELD}/reversal-requests", accepted, status=202)
    propose = calls(
        tool_use(
            "toolu_1",
            "propose_reversal",
            transaction_id=HELD,
            reason="The provider contradicted the capture.",
        ),
        input_tokens=40_000,
        output_tokens=500,
    )
    model = ScriptedModel(propose)
    limits = Limits(max_total_tokens=50_000)
    result = make_agent(model, api, tmp_path, allow_proposals=True, limits=limits).diagnose(HELD)
    assert posts(payflow) == 1
    assert result.outcome == "budget_exhausted"
    assert total_tokens(result.usage) <= 50_000
    assert result.diagnosis.proposal_id == CASE


def test_the_cost_budget_holds_on_every_call(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(recorded("dev_unknown_outcome", "case_file"))
    model = ScriptedModel(*endless_reads(10))
    limits = Limits(max_cost_usd=0.25)
    result = make_agent(model, api, tmp_path, limits=limits).diagnose(HELD)
    assert result.outcome == "budget_exhausted"
    assert result.cost_usd is not None
    assert result.cost_usd <= 0.25
    assert all(request["max_tokens"] <= Limits().max_output_tokens for request in model.requests)


def test_pause_turn_and_refusal_end_the_run_without_resending(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    for stop in ("pause_turn", "refusal"):
        model = ScriptedModel(message(stop_reason=stop), answer({}))
        result = make_agent(model, api, tmp_path).diagnose(HELD)
        assert len(model.requests) == 1
        assert result.outcome in {"model_error", "refused"}
