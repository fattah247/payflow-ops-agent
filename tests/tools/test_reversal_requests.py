"""PayFlowApi.request_reversal against the agent key's recorded calls (fixtures/payflow/agent)."""

import json

import pytest

from payflow_ops_agent.payflow_client import (
    PayFlowClientError,
    PayFlowNotFoundError,
)
from payflow_ops_agent.tools.payflow_api import PayFlowApi

from .fake_payflow import FakePayFlow, recorded, scenario

HELD: str = scenario("agent")["paymentIntentId"]
NOTE = "Chargeback after payout; the provider asks for the money back."


def test_accepted_proposal(payflow: FakePayFlow, api: PayFlowApi) -> None:
    envelope = recorded("agent", "reversal_request_accepted")
    payflow.replay(envelope)
    key = envelope["request"]["headers"]["Idempotency-Key"]
    proposal = api.request_reversal(HELD, note=NOTE, idempotency_key=key)
    [sent] = payflow.requests
    assert sent.method == "POST"
    assert sent.headers["Idempotency-Key"] == key
    assert json.loads(sent.content) == {"note": NOTE}
    assert proposal.status == 202
    assert not proposal.replayed
    assert proposal.case.status == "AWAITING_APPROVAL"
    assert proposal.case.proposed_action == "REQUIRE_REVERSAL"
    assert proposal.case.proposed_by == "agent:ops-agent"
    assert proposal.case.proposal_note == NOTE


def test_same_key_is_replayed(payflow: FakePayFlow, api: PayFlowApi) -> None:
    envelope = recorded("agent", "reversal_request_replayed")
    payflow.replay(envelope)
    proposal = api.request_reversal(
        HELD, note=NOTE, idempotency_key=envelope["request"]["headers"]["Idempotency-Key"]
    )
    assert proposal.replayed
    assert (
        proposal.case.id == recorded("agent", "reversal_request_accepted")["response"]["body"]["id"]
    )


@pytest.mark.parametrize(
    ("name", "error", "code"),
    [
        ("reversal_request_already_proposed", PayFlowClientError, "REVERSAL_ALREADY_PROPOSED"),
        ("reversal_request_not_applicable", PayFlowClientError, "REVERSAL_NOT_APPLICABLE"),
        ("reversal_request_unknown_payment", PayFlowNotFoundError, "PAYMENT_INTENT_NOT_FOUND"),
    ],
)
def test_refusals_are_typed(
    payflow: FakePayFlow, api: PayFlowApi, name: str, error: type[Exception], code: str
) -> None:
    envelope = recorded("agent", name)
    payflow.replay(envelope)
    payment = envelope["request"]["path"].split("/")[3]
    with pytest.raises(error) as info:
        api.request_reversal(payment, note=NOTE, idempotency_key="k")
    assert getattr(info.value, "code", None) == code
    assert len(payflow.requests) == 1, "a refused POST is never resent"
