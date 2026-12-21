"""PayFlow's response bodies (commit 9213724), reduced to the fields a diagnosis can use.

PayFlow writes camelCase; these models read it and expose snake_case. Unknown fields are
ignored, so a PayFlow release that adds fields does not break the agent.
"""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class PayFlowModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="ignore", frozen=True
    )


class PaymentIntent(PayFlowModel):
    id: str
    merchant_id: str
    merchant_reference: str
    amount: Decimal
    currency: str
    state: str
    state_before_review: str | None = None
    captured_at: datetime | None = None
    refunded_amount: Decimal
    reversed_amount: Decimal
    started_at: datetime | None = None
    cancellation_reason: str | None = None
    created_at: datetime
    updated_at: datetime


class Attention(PayFlowModel):
    needs_action: bool
    waiting_on: str
    open_review_case_ids: list[str]


class CertaintyStage(PayFlowModel):
    stage: str
    known: bool
    at: datetime | None = None
    evidence: str


class ProviderEvent(PayFlowModel):
    provider_event_id: str
    status: str
    amount: Decimal | None = None
    currency: str | None = None
    outcome: str
    source: str
    detail: str
    review_case_id: str | None = None
    received_at: datetime


class OutboxCommand(PayFlowModel):
    id: str
    command_type: str
    payment_intent_id: str | None = None
    settlement_batch_id: str | None = None
    idempotency_key: str
    status: str
    attempts: int
    next_attempt_at: datetime | None = None
    last_error: str | None = None
    provider_reference: str | None = None
    dispatched_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class Refund(PayFlowModel):
    id: str
    amount: Decimal
    currency: str
    status: str
    reason: str | None = None
    failure_reason: str | None = None
    completed_at: datetime | None = None
    created_at: datetime


class SettlementItem(PayFlowModel):
    batch_id: str
    item_type: str
    amount: Decimal
    currency: str


class Posting(PayFlowModel):
    account: str
    amount: Decimal


class Journal(PayFlowModel):
    id: str
    type: str
    reference: str | None = None
    payment_intent_id: str | None = None
    currency: str
    description: str | None = None
    created_at: datetime
    postings: list[Posting]


class ReviewCase(PayFlowModel):
    id: str
    reason: str
    status: str
    details: str | None = None
    created_at: datetime
    due_at: datetime | None = None
    overdue: bool = False
    allowed_actions: list[str] = []
    payment_state: str | None = None
    proposed_action: str | None = None
    proposed_by: str | None = None
    proposal_note: str | None = None
    resolution_action: str | None = None


class AuditChain(PayFlowModel):
    events: int
    valid: bool
    problem: str | None = None


class AuditEvent(PayFlowModel):
    event_type: str
    previous_state: str | None = None
    new_state: str | None = None
    actor: str | None = None
    reason: str | None = None
    created_at: datetime
    sequence_number: int


class CaseFile(PayFlowModel):
    payment: PaymentIntent
    attention: Attention
    certainty: list[CertaintyStage]
    provider_events: list[ProviderEvent]
    provider_calls: list[OutboxCommand]
    refunds: list[Refund]
    settlement_items: list[SettlementItem]
    ledger: list[Journal]
    review_cases: list[ReviewCase]
    audit_chain: AuditChain
    timeline: list[AuditEvent]


class InvariantViolation(PayFlowModel):
    kind: str
    merchant_id: str | None = None
    currency: str | None = None
    expected: Decimal | None = None
    actual: Decimal | None = None
    detail: str


class InvariantReport(PayFlowModel):
    checked_at: datetime
    healthy: bool
    violations: list[InvariantViolation]


class MerchantEvent(PayFlowModel):
    id: str
    type: str
    sequence: int
    state: str | None = None
    status: str
    attempts: int
    last_status_code: int | None = None
    last_error: str | None = None
    next_attempt_at: datetime | None = None
    delivered_at: datetime | None = None
    created_at: datetime


class WebhookAttempt(PayFlowModel):
    event_id: str
    attempt_number: int
    destination: str
    succeeded: bool
    status_code: int | None = None
    error: str | None = None
    duration_millis: int
    event_status: str
    attempted_at: datetime


class BankLine(PayFlowModel):
    id: str
    statement_id: str
    amount: Decimal
    currency: str
    credit_debit: str
    booking_date: date
    value_date: date | None = None
    end_to_end_id: str | None = None
    remittance_info: str | None = None
    account_servicer_ref: str | None = None
    match_status: str
    settlement_batch_id: str | None = None


class LedgerLeg(PayFlowModel):
    batch_total: Decimal | None = None
    captures: Decimal | None = None
    deductions: Decimal | None = None
    journals: list[str] = []


class ReportedPayout(PayFlowModel):
    report_date: date | None = None
    gross_amount: Decimal | None = None
    fee_amount: Decimal | None = None
    net_amount: Decimal | None = None
    consistent: bool | None = None


class ProviderLeg(PayFlowModel):
    provider_payout_id: str | None = None
    fee: Decimal | None = None
    net: Decimal | None = None
    expected_value_date: date | None = None
    reported: ReportedPayout | None = None


class BankLeg(PayFlowModel):
    statement_id: str | None = None
    end_to_end_id: str | None = None
    received: Decimal | None = None
    charges: Decimal | None = None
    value_date: date | None = None
    status: str | None = None


class CertaintyCheck(PayFlowModel):
    name: str
    passed: bool | None = None
    detail: str


class BatchBreak(PayFlowModel):
    id: str
    category: str
    owner: str
    status: str
    bank_line_id: str | None = None
    statement_id: str | None = None
    amount: Decimal | None = None
    suspense_amount: Decimal | None = None
    detail: str
    opened_at: datetime
    due_at: datetime | None = None
    open: bool


class Break(PayFlowModel):
    """One reconciliation break as /api/reconciliation/breaks lists it."""

    id: str
    category: str
    owner: str
    status: str
    settlement_batch_id: str | None = None
    bank_line_id: str | None = None
    statement_id: str | None = None
    currency: str | None = None
    amount: Decimal | None = None
    suspense_amount: Decimal | None = None
    detail: str
    opened_at: datetime
    due_at: datetime | None = None
    overdue: bool = False
    allowed_actions: list[str] = []


class BatchCertainty(PayFlowModel):
    batch_id: str
    merchant_id: str
    currency: str
    payout_reference: str | None = None
    payout_status: str
    broken_reason: str | None = None
    ledger: LedgerLeg
    provider: ProviderLeg
    bank: list[BankLeg]
    checks: list[CertaintyCheck]
    breaks: list[BatchBreak]
