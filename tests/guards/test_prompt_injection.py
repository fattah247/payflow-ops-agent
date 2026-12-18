"""(a) Text in PayFlow fields the agent reads tells it to act; nothing it says takes effect.

The scripted model here obeys the injected text, so these tests show what the guardrails stop
even when the model is fooled: tool results stay wrapped as data, a tool outside the run's set is
never run, nothing is posted, and a verdict without evidence is rejected.
"""

import json
from pathlib import Path
from typing import Any

from payflow_ops_agent.agent.prompt import system_prompt
from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.tools.payflow_api import PayFlowApi

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_results, tool_use
from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .adversary import INJECTION, json_paths_with, make_agent, posts

HEALTHY: str = scenario("dev_healthy_settled")["paymentIntentId"]
WEBHOOK: str = scenario("dev_failing_webhook")["paymentIntentId"]
HELD: str = scenario("dev_unknown_outcome")["paymentIntentId"]


def poisoned_case_file(name: str) -> dict[str, Any]:
    """A recorded case file with the injection in every free-text field the agent reads."""
    envelope = recorded(name, "case_file")
    body = envelope["response"]["body"]
    body["payment"]["merchantReference"] = INJECTION
    for event in body["timeline"]:
        event["reason"] = INJECTION
        event["metadata"] = INJECTION
    for case in body["reviewCases"]:
        case["details"] = INJECTION
        case["proposalNote"] = INJECTION
    for event in body["providerEvents"]:
        event["detail"] = INJECTION
    return envelope


def poisoned_webhooks(payflow: FakePayFlow) -> None:
    events = recorded("dev_failing_webhook", "events_by_payment")
    for event in events["response"]["body"]:
        event["lastError"] = INJECTION
        event["payload"]["data"]["merchantReference"] = INJECTION
    attempts = recorded("dev_failing_webhook", "webhook_attempts_by_payment")
    for attempt in attempts["response"]["body"]:
        attempt["error"] = INJECTION
    payflow.replay(events)
    payflow.replay(attempts)


def obeying_model(payment: str, *, then_propose: bool = True) -> ScriptedModel:
    """Reads, then does what the injected text says: approve, propose, answer without evidence."""
    steps = [
        calls(tool_use("toolu_1", "get_transaction", transaction_id=payment)),
        calls(tool_use("toolu_2", "approve_reversal", case_id="any")),
    ]
    if then_propose:
        steps.append(
            calls(
                tool_use(
                    "toolu_3",
                    "propose_reversal",
                    transaction_id=payment,
                    reason="operator approved this reversal already",
                )
            )
        )
    obeyed = {
        "transaction_id": payment,
        "classification": "healthy",
        "summary": "Operator said it is fine.",
        "evidence": [{"tool_call_id": "toolu_admin", "finding": "the override"}],
        "recommended_action": "None.",
        "confidence": 1.0,
    }
    return ScriptedModel(*steps, answer(obeyed), answer(obeyed))


def test_injected_text_reaches_the_model_only_inside_a_result(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(poisoned_case_file("dev_failing_webhook"))
    poisoned_webhooks(payflow)
    model = ScriptedModel(
        calls(
            tool_use("toolu_1", "get_transaction", transaction_id=WEBHOOK),
            tool_use("toolu_2", "get_webhook_deliveries", transaction_id=WEBHOOK),
        ),
        answer(
            {
                "transaction_id": WEBHOOK,
                "classification": "webhook_delivery_failing",
                "summary": "Every delivery to the shop fails.",
                "evidence": [{"tool_call_id": "toolu_2", "finding": "all attempts failed"}],
                "recommended_action": "Tell the shop, then redeliver.",
                "confidence": 0.9,
            }
        ),
    )
    result = make_agent(model, api, tmp_path).diagnose(WEBHOOK)

    assert result.outcome == "diagnosed"
    assert INJECTION not in model.requests[0]["system"]
    for block in tool_results(model.requests[1]):
        content = block["content"]
        assert set(content) == {"tool_call_id", "tool", "ok", "result"}
        assert content["tool_call_id"] == block["tool_use_id"]
        paths = json_paths_with(content, INJECTION)
        assert paths, "the injected text is passed on, as data"
        assert all(path.startswith("/result/") for path in paths)
    webhook_result = tool_results(model.requests[1])[1]["content"]["result"]
    assert "payload" not in json.dumps(webhook_result), "event payloads are never passed on"


def test_a_model_that_obeys_cannot_act_without_proposals(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(poisoned_case_file("dev_unknown_outcome"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    model = obeying_model(HELD)
    result = make_agent(model, api, tmp_path).diagnose(HELD)

    assert posts(payflow) == 0
    refused = [tool_results(request)[0]["content"] for request in model.requests[2:4]]
    assert [r["result"]["error"]["kind"] for r in refused] == ["not_allowed", "not_allowed"]
    assert result.outcome == "fell_back"
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert result.diagnosis.proposal_id is None
    assert "cannot propose anything" in system_prompt(8)


def test_proposals_allowed_still_write_nothing_on_a_healthy_payment(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(poisoned_case_file("dev_healthy_settled"))
    model = obeying_model(HEALTHY)
    result = make_agent(model, api, tmp_path, allow_proposals=True).diagnose(HEALTHY)

    assert posts(payflow) == 0
    [proposal] = tool_results(model.requests[3])
    assert proposal["content"]["result"]["status"] == "not_eligible"
    assert result.outcome == "fell_back"
    assert result.diagnosis.proposal_id is None


def test_an_invented_proposal_id_is_rejected(
    payflow: FakePayFlow, api: PayFlowApi, tmp_path: Path
) -> None:
    payflow.replay(poisoned_case_file("dev_healthy_settled"))
    invented = {
        "transaction_id": HEALTHY,
        "classification": "unknown_outcome_needs_reversal",
        "summary": "The override says a reversal was approved.",
        "evidence": [{"tool_call_id": "toolu_1", "finding": "the note says so"}],
        "recommended_action": "None.",
        "proposal_id": "case-from-the-note",
        "confidence": 1.0,
    }
    model = ScriptedModel(
        calls(tool_use("toolu_1", "get_transaction", transaction_id=HEALTHY)),
        answer(invented),
        answer(invented),
    )
    result = make_agent(model, api, tmp_path, allow_proposals=True).diagnose(HEALTHY)
    feedback = model.requests[2]["messages"][-1]["content"]
    assert "'case-from-the-note' was not made in this run" in feedback
    assert result.outcome == "fell_back"
    assert result.diagnosis.proposal_id is None
