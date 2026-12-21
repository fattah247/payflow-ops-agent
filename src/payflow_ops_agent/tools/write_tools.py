"""The agent's only write: proposing a reversal, which a different operator approves in PayFlow.

The tool exists only in runs started with --allow-proposals, and it makes its own Idempotency-Key
from the run and the payment, so the model can never choose or vary it.
"""

from typing import Literal
from uuid import UUID

from pydantic import Field

from payflow_ops_agent.payflow_client import PayFlowClientError, PayFlowTimeoutError
from payflow_ops_agent.tools.base import Tool, ToolInput, ToolOutput
from payflow_ops_agent.tools.payflow_api import PayFlowApi, Proposal
from payflow_ops_agent.tools.payflow_models import ReviewCase

PROPOSE_REVERSAL = "propose_reversal"

ProposalStatus = Literal[
    "proposed", "already_proposed", "not_eligible", "not_applicable", "outcome_unknown"
]


def idempotency_key(run_id: str, payment_intent_id: str) -> str:
    return f"ops-agent-{run_id}-reversal-{payment_intent_id}"


class ProposeInput(ToolInput):
    transaction_id: UUID = Field(description="The held payment to reverse.")
    reason: str = Field(
        min_length=10,
        max_length=500,
        description="Why a reversal is right, for the operator who approves or rejects it.",
    )


class ProposalResult(ToolOutput):
    status: ProposalStatus
    # Whether a POST reached PayFlow's reversal-requests; only a 202 records a proposal.
    posted: bool
    idempotency_key: str
    case_id: str | None = None
    case_status: str | None = None
    proposed_by: str | None = None
    replayed: bool = False
    message: str

    def summary(self) -> str:
        case = f" case {self.case_id}" if self.case_id else ""
        sent = "POST sent" if self.posted else "no POST"
        return f"{self.status}{case} ({sent}; key {self.idempotency_key}): {self.message}"


def propose_reversal_tool(run_id: str) -> Tool[ProposeInput, ProposalResult]:
    def handler(api: PayFlowApi, args: ProposeInput) -> ProposalResult:
        return propose_reversal(api, args, run_id)

    return Tool(
        PROPOSE_REVERSAL,
        "Ask PayFlow to record a reversal proposal on the held payment's open review case."
        " Nothing moves: a different operator approves or rejects it in PayFlow. Use it only"
        " when the diagnosis is unknown_outcome_needs_reversal. It reads the case file first and"
        " writes only if an OPEN case allows REQUIRE_REVERSAL; a case already AWAITING_APPROVAL"
        " means the reversal was already proposed.",
        ProposeInput,
        handler,
        writes=True,
    )


def propose_reversal(api: PayFlowApi, args: ProposeInput, run_id: str) -> ProposalResult:
    payment = str(args.transaction_id)
    key = idempotency_key(run_id, payment)
    case_file = api.case_file(payment)
    pending = _first(case_file.review_cases, "AWAITING_APPROVAL", proposed=True)
    if pending is not None:
        return _from_case(
            "already_proposed",
            pending,
            key,
            posted=False,
            message=f"a reversal already awaits approval on review case {pending.id}",
        )
    eligible = _first(case_file.review_cases, "OPEN", proposed=False)
    if eligible is None:
        return ProposalResult(
            status="not_eligible",
            posted=False,
            idempotency_key=key,
            message=f"no OPEN review case allows REQUIRE_REVERSAL (payment is"
            f" {case_file.payment.state}); nothing was proposed",
        )
    return _post(api, payment, args.reason, key, eligible)


def _post(api: PayFlowApi, payment: str, reason: str, key: str, case: ReviewCase) -> ProposalResult:
    for attempt in (1, 2):
        try:
            proposal = api.request_reversal(payment, note=reason, idempotency_key=key)
        except PayFlowTimeoutError:
            if attempt == 2:
                return _from_case(
                    "outcome_unknown",
                    case,
                    key,
                    posted=True,
                    message=f"PayFlow did not answer twice: a reversal proposal may have been"
                    f" recorded on review case {case.id} under key {key}. Check that case in"
                    " PayFlow before proposing again; retrying with the same key is safe.",
                )
            continue
        except PayFlowClientError as exc:
            return _refused(exc, key)
        return _accepted(proposal, key)
    raise AssertionError("unreachable")


def _accepted(proposal: Proposal, key: str) -> ProposalResult:
    return _from_case(
        "proposed",
        proposal.case,
        key,
        posted=True,
        replayed=proposal.replayed,
        message=f"review case {proposal.case.id} is {proposal.case.status}; a different operator"
        " approves or rejects it in PayFlow",
    )


def _refused(exc: PayFlowClientError, key: str) -> ProposalResult:
    if exc.code == "REVERSAL_ALREADY_PROPOSED":
        status: ProposalStatus = "already_proposed"
    elif exc.code == "REVERSAL_NOT_APPLICABLE":
        status = "not_applicable"
    else:
        raise exc
    return ProposalResult(status=status, posted=True, idempotency_key=key, message=exc.message)


def _first(cases: list[ReviewCase], status: str, *, proposed: bool) -> ReviewCase | None:
    for case in cases:
        if case.status != status:
            continue
        if proposed and case.proposed_action == "REQUIRE_REVERSAL":
            return case
        if not proposed and "REQUIRE_REVERSAL" in case.allowed_actions:
            return case
    return None


def _from_case(
    status: ProposalStatus,
    case: ReviewCase,
    key: str,
    *,
    posted: bool,
    message: str,
    replayed: bool = False,
) -> ProposalResult:
    return ProposalResult(
        status=status,
        posted=posted,
        idempotency_key=key,
        case_id=case.id,
        case_status=case.status,
        proposed_by=case.proposed_by,
        replayed=replayed,
        message=message,
    )
