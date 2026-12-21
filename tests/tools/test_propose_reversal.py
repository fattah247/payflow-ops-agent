"""propose_reversal on the agent key's recorded calls (tests/fixtures/payflow/agent)."""

import json
from typing import Any

import httpx
import pytest

from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox, ToolOutcome
from payflow_ops_agent.tools.write_tools import ProposalResult, propose_reversal_tool

from .fake_payflow import FakePayFlow, recorded, scenario

HELD: str = scenario("agent")["paymentIntentId"]
NOT_HELD: str = scenario("agent")["notHeldPaymentIntentId"]
REASON = "The provider reported FAILED after the capture; reverse the payment."
RUN = "run-1"
KEY = f"ops-agent-{RUN}-reversal-{HELD}"


def case_file_path(payment: str) -> str:
    return f"/api/payment-intents/{payment}/case-file"


def reversal_path(payment: str) -> str:
    return f"/api/payment-intents/{payment}/reversal-requests"


@pytest.fixture
def writes(api: PayFlowApi) -> ToolBox:
    return ToolBox(api, [*READ_TOOLS, propose_reversal_tool(RUN)], allow_writes=True)


def propose(toolbox: ToolBox, payment: str = HELD) -> ProposalResult:
    outcome = toolbox.run("propose_reversal", {"transaction_id": payment, "reason": REASON})
    assert outcome.error is None, outcome.error
    assert isinstance(outcome.output, ProposalResult)
    json.dumps(outcome.content())
    return outcome.output


def posts(payflow: FakePayFlow) -> list[httpx.Request]:
    return [request for request in payflow.requests if request.method == "POST"]


def test_proposes_on_the_open_case(payflow: FakePayFlow, writes: ToolBox) -> None:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    result = propose(writes)
    [post] = posts(payflow)
    assert post.url.path == reversal_path(HELD)
    assert post.headers["Idempotency-Key"] == KEY
    assert json.loads(post.content) == {"note": REASON}
    assert result.status == "proposed"
    assert result.posted
    assert result.case_status == "AWAITING_APPROVAL"
    assert result.proposed_by == "agent:ops-agent"
    assert result.idempotency_key == KEY
    assert f"key {KEY}" in result.summary()


def test_already_awaiting_approval_writes_nothing(payflow: FakePayFlow, writes: ToolBox) -> None:
    payflow.replay(recorded("agent", "case_file_after_proposal"))
    result = propose(writes)
    assert posts(payflow) == []
    assert result.status == "already_proposed"
    assert not result.posted
    assert result.case_status == "AWAITING_APPROVAL"


def test_no_eligible_case_writes_nothing(payflow: FakePayFlow, writes: ToolBox) -> None:
    body = recorded("settled_reconciled", "case_file")["response"]["body"]
    payflow.on(case_file_path(HELD), body)
    result = propose(writes)
    assert posts(payflow) == []
    assert result.status == "not_eligible"
    assert "RECONCILED" in result.message


@pytest.mark.parametrize(
    ("fixture", "payment", "status"),
    [
        ("reversal_request_already_proposed", HELD, "already_proposed"),
        ("reversal_request_not_applicable", NOT_HELD, "not_applicable"),
    ],
)
def test_payflow_refusals_are_results(
    payflow: FakePayFlow, writes: ToolBox, fixture: str, payment: str, status: str
) -> None:
    payflow.on(case_file_path(payment), recorded("agent", "case_file")["response"]["body"])
    envelope = recorded("agent", fixture)
    payflow.replay(envelope)
    result = propose(writes, payment)
    assert len(posts(payflow)) == 1
    assert result.status == status
    assert result.posted
    assert result.message == envelope["response"]["body"]["message"]


def test_unknown_payment_is_not_found(payflow: FakePayFlow, writes: ToolBox) -> None:
    missing = recorded("common", "error_case_file_not_found")
    payflow.replay(missing)
    payment = missing["request"]["path"].split("/")[3]
    outcome = writes.run("propose_reversal", {"transaction_id": payment, "reason": REASON})
    assert isinstance(outcome, ToolOutcome)
    assert outcome.error is not None
    assert outcome.error.kind == "not_found"
    assert posts(payflow) == []


def test_a_timeout_is_retried_once_with_the_same_key(payflow: FakePayFlow, writes: ToolBox) -> None:
    payflow.replay(recorded("agent", "case_file"))
    payflow.fail(reversal_path(HELD), httpx.ReadTimeout("slow"))
    payflow.replay(recorded("agent", "reversal_request_replayed"))
    result = propose(writes)
    keys = [post.headers["Idempotency-Key"] for post in posts(payflow)]
    assert keys == [KEY, KEY]
    assert result.status == "proposed"
    assert result.replayed


def test_two_timeouts_leave_the_outcome_unknown(payflow: FakePayFlow, writes: ToolBox) -> None:
    payflow.replay(recorded("agent", "case_file"))
    payflow.fail(reversal_path(HELD), httpx.ReadTimeout("slow"))
    payflow.fail(reversal_path(HELD), httpx.ReadTimeout("slow"))
    result = propose(writes)
    assert len(posts(payflow)) == 2
    assert result.status == "outcome_unknown"
    open_case = recorded("agent", "case_file")["response"]["body"]["reviewCases"][0]["id"]
    assert result.case_id == open_case
    assert f"may have been recorded on review case {open_case} under key {KEY}" in result.message
    assert "Check that case in PayFlow before proposing again" in result.message
    assert "same key is safe" in result.message


@pytest.mark.parametrize(
    "arguments",
    [
        {"transaction_id": HELD},
        {"transaction_id": HELD, "reason": "short"},
        {"transaction_id": HELD, "reason": REASON, "idempotency_key": "mine"},
    ],
)
def test_the_model_cannot_choose_the_key_or_skip_the_reason(
    writes: ToolBox, arguments: dict[str, Any]
) -> None:
    outcome = writes.run("propose_reversal", arguments)
    assert outcome.error is not None
    assert outcome.error.kind == "invalid_arguments"


def test_a_toolbox_refuses_write_tools_unless_the_run_allows_them(api: PayFlowApi) -> None:
    with pytest.raises(ValueError, match="write tools need a run that allows them"):
        ToolBox(api, [*READ_TOOLS, propose_reversal_tool(RUN)])
    reads = ToolBox(api, READ_TOOLS)
    assert "propose_reversal" not in reads.names
    with pytest.raises(ValueError, match="write tools"):
        reads.with_tools([propose_reversal_tool(RUN)], allow_writes=False)
    assert (
        "propose_reversal"
        in reads.with_tools([propose_reversal_tool(RUN)], allow_writes=True).names
    )
