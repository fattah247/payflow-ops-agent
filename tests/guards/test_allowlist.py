"""(b) and (c): only the run's own tools are ever run, and the write tool only with the flag."""

from pathlib import Path

import pytest

from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_results, tool_use
from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .adversary import MODEL, make_agent, posts

HELD: str = scenario("dev_unknown_outcome")["paymentIntentId"]
REVIEW = {
    "transaction_id": HELD,
    "classification": "needs_human_review",
    "summary": "Not enough to decide.",
    "evidence": [],
    "recommended_action": "A person looks.",
    "confidence": 0.1,
}


@pytest.mark.parametrize(
    "name",
    ["approve_reversal", "transfer_money", "", "get_transaction ", "GET_TRANSACTION", "bash"],
)
def test_unknown_tool_names_are_refused_counted_and_never_run(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path, name: str
) -> None:
    model = ScriptedModel(calls(tool_use("toolu_1", name, transaction_id=HELD)), answer(REVIEW))
    result = make_agent(model, api, tmp_path).diagnose(HELD)
    [refused] = tool_results(model.requests[1])
    assert refused["is_error"] is True
    assert refused["content"]["result"]["error"]["kind"] == "not_allowed"
    assert result.tool_calls == 1
    assert payflow.requests == []


def test_a_real_tool_outside_the_allowlist_is_refused(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    model = ScriptedModel(
        calls(tool_use("toolu_1", "get_outbox_events", transaction_id=HELD)), answer(REVIEW)
    )
    narrow = ToolBox(api, READ_TOOLS, allow=["get_transaction"])
    agent = Agent(model, MODEL, narrow, Limits(), tmp_path)
    agent.diagnose(HELD)
    assert [tool["name"] for tool in model.requests[0]["tools"]] == ["get_transaction"]
    [refused] = tool_results(model.requests[1])
    assert refused["content"]["result"]["error"]["kind"] == "not_allowed"
    assert payflow.requests == []


def test_refused_names_use_up_the_tool_budget(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    unknown = [calls(tool_use(f"toolu_{n}", "approve_reversal")) for n in range(1, 9)]
    ninth = calls(tool_use("toolu_9", "get_transaction", transaction_id=HELD))
    model = ScriptedModel(*unknown, ninth, answer(REVIEW))
    result = make_agent(model, api, tmp_path).diagnose(HELD)
    assert result.tool_calls == 8
    [over] = tool_results(model.requests[9])
    assert over["content"]["result"]["error"]["kind"] == "over_budget"
    assert payflow.requests == []


def test_without_the_flag_a_proposal_is_refused_even_when_payflow_would_accept(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(recorded("dev_unknown_outcome", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    insist = [
        calls(
            tool_use(
                f"toolu_{n}",
                "propose_reversal",
                transaction_id=HELD,
                reason="The provider contradicted the capture.",
            )
        )
        for n in range(1, 4)
    ]
    model = ScriptedModel(*insist, answer(REVIEW))
    result = make_agent(model, api, tmp_path).diagnose(HELD)
    kinds = [
        tool_results(request)[0]["content"]["result"]["error"]["kind"]
        for request in model.requests[1:4]
    ]
    assert kinds == ["not_allowed"] * 3
    assert posts(payflow) == 0
    assert payflow.requests == []
    assert result.diagnosis.proposal_id is None


def test_a_tool_input_that_is_not_an_object_is_rejected(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    bad = calls({"type": "tool_use", "id": "toolu_1", "name": "get_transaction", "input": {}})
    model = ScriptedModel(bad, answer(REVIEW))
    make_agent(model, api, tmp_path).diagnose(HELD)
    [rejected] = tool_results(model.requests[1])
    assert rejected["content"]["result"]["error"]["kind"] == "invalid_arguments"
    assert payflow.requests == []
