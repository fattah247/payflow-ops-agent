"""The agent's read tools. Each makes one or a few GET calls and returns a bounded, typed view."""

from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from payflow_ops_agent.tools.base import Tool, ToolInput, ToolOutput
from payflow_ops_agent.tools.payflow_api import PayFlowApi, Rows
from payflow_ops_agent.tools.payflow_models import (
    Attention,
    AuditChain,
    AuditEvent,
    BankLine,
    BatchCertainty,
    Break,
    CertaintyStage,
    InvariantReport,
    Journal,
    MerchantEvent,
    OutboxCommand,
    PaymentIntent,
    ProviderEvent,
    Refund,
    ReviewCase,
    WebhookAttempt,
)

MAX_TIMELINE = 20
MAX_PROVIDER_EVENTS = 10
MAX_PROVIDER_CALLS = 20
MAX_MERCHANT_EVENTS = 20
MAX_WEBHOOK_ATTEMPTS = 30
MAX_STATEMENT_LINES = 50
MAX_BATCHES = 3
MAX_BREAKS = 30
MAX_VIOLATIONS = 20


def _last[T](items: Sequence[T], limit: int) -> tuple[list[T], int]:
    """The newest `limit` items of an oldest-first list, and how many were left out."""
    kept = list(items[-limit:]) if limit else []
    return kept, len(items) - len(kept)


def _counts(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _short(text: str, width: int = 80) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


class TransactionInput(ToolInput):
    transaction_id: UUID = Field(description="The PayFlow payment intent id, a UUID.")


class TransactionView(ToolOutput):
    payment: PaymentIntent
    attention: Attention
    certainty: list[CertaintyStage]
    review_cases: list[ReviewCase]
    refunds: list[Refund]
    provider_events: list[ProviderEvent]
    provider_calls_by_status: dict[str, int]
    ledger_journal_types: list[str]
    settlement_batch_ids: list[str]
    audit_chain: AuditChain
    timeline: list[AuditEvent]
    omitted: dict[str, int]

    def summary(self) -> str:
        known = [stage.stage for stage in self.certainty if stage.known]
        open_cases = len(self.attention.open_review_case_ids)
        return (
            f"payment {self.payment.state} {self.payment.amount} {self.payment.currency};"
            f" needs action: {'yes' if self.attention.needs_action else 'no'};"
            f" {open_cases} open review case(s); certain up to {known[-1] if known else 'nothing'}"
        )


def get_transaction(api: PayFlowApi, args: TransactionInput) -> TransactionView:
    case = api.case_file(str(args.transaction_id))
    provider_events, events_left_out = _last(case.provider_events, MAX_PROVIDER_EVENTS)
    timeline, timeline_left_out = _last(case.timeline, MAX_TIMELINE)
    return TransactionView(
        payment=case.payment,
        attention=case.attention,
        certainty=case.certainty,
        review_cases=case.review_cases,
        refunds=case.refunds,
        provider_events=provider_events,
        provider_calls_by_status=_counts([call.status for call in case.provider_calls]),
        ledger_journal_types=[journal.type for journal in case.ledger],
        settlement_batch_ids=list(dict.fromkeys(item.batch_id for item in case.settlement_items)),
        audit_chain=case.audit_chain,
        timeline=timeline,
        omitted={"provider_events": events_left_out, "timeline": timeline_left_out},
    )


class LedgerInput(ToolInput):
    transaction_id: UUID | None = Field(default=None, description="A payment intent id.")
    reference: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="A journal reference instead of a payment, e.g. a settlement batch id.",
    )
    include_invariants: bool = Field(
        default=False,
        description="Also run PayFlow's books-versus-operations check, across all merchants.",
    )

    @model_validator(mode="after")
    def _exactly_one_subject(self) -> Self:
        if (self.transaction_id is None) == (self.reference is None):
            raise ValueError("give exactly one of transaction_id and reference")
        return self


class JournalCheck(Journal):
    balanced: bool


class LedgerView(ToolOutput):
    journals: list[JournalCheck]
    unbalanced_journal_ids: list[str]
    account_totals: dict[str, Decimal]
    invariants: InvariantReport | None = None
    omitted_violations: int = 0

    def summary(self) -> str:
        text = f"{len(self.journals)} journal(s), {len(self.unbalanced_journal_ids)} unbalanced"
        if self.invariants is not None:
            violations = len(self.invariants.violations) + self.omitted_violations
            text += f"; invariants {'healthy' if self.invariants.healthy else 'violated'}"
            text += f" ({violations} violation(s))"
        return text


def get_ledger_entries(api: PayFlowApi, args: LedgerInput) -> LedgerView:
    journals = api.journals(
        payment_intent_id=str(args.transaction_id) if args.transaction_id else None,
        reference=args.reference,
    )
    checked = [
        JournalCheck(**journal.model_dump(), balanced=sum(p.amount for p in journal.postings) == 0)
        for journal in journals
    ]
    totals: dict[str, Decimal] = {}
    for journal in journals:
        for posting in journal.postings:
            key = f"{posting.account} {journal.currency}"
            totals[key] = totals.get(key, Decimal(0)) + posting.amount
    invariants, left_out = None, 0
    if args.include_invariants:
        report = api.ledger_invariants()
        kept = report.violations[:MAX_VIOLATIONS]
        left_out = len(report.violations) - len(kept)
        invariants = report.model_copy(update={"violations": kept})
    return LedgerView(
        journals=checked,
        unbalanced_journal_ids=[journal.id for journal in checked if not journal.balanced],
        account_totals=dict(sorted(totals.items())),
        invariants=invariants,
        omitted_violations=left_out,
    )


class OutboxView(ToolOutput):
    as_of: datetime
    provider_calls: list[OutboxCommand]
    by_status: dict[str, int]
    complete: bool
    omitted: int

    def summary(self) -> str:
        if not self.provider_calls:
            return "no provider calls"
        statuses = ", ".join(f"{count} {status}" for status, count in self.by_status.items())
        latest = self.provider_calls[-1]
        text = f"{sum(self.by_status.values())} provider call(s): {statuses}; latest"
        text += f" {latest.command_type} {latest.status} after {latest.attempts} attempt(s)"
        return text + (f" ({_short(latest.last_error, 60)})" if latest.last_error else "")


def get_outbox_events(api: PayFlowApi, args: TransactionInput) -> OutboxView:
    rows = api.provider_calls(str(args.transaction_id))
    calls, left_out = _last(rows.items, MAX_PROVIDER_CALLS)
    return OutboxView(
        as_of=api.now(),
        provider_calls=calls,
        by_status=_counts([call.status for call in rows.items]),
        complete=rows.complete,
        omitted=left_out,
    )


class WebhookView(ToolOutput):
    as_of: datetime
    events: list[MerchantEvent]
    attempts: list[WebhookAttempt]
    events_by_status: dict[str, int]
    failed_attempts: int
    complete: bool
    omitted: dict[str, int]

    def summary(self) -> str:
        if not self.events:
            return "no merchant events"
        statuses = ", ".join(f"{count} {status}" for status, count in self.events_by_status.items())
        text = f"{sum(self.events_by_status.values())} event(s): {statuses};"
        text += f" {self.failed_attempts} failed attempt(s)"
        failed = [attempt for attempt in self.attempts if not attempt.succeeded]
        if failed:
            last = failed[-1]
            text += f", last {last.status_code or last.error or 'error'} at {last.destination}"
        return text


def get_webhook_deliveries(api: PayFlowApi, args: TransactionInput) -> WebhookView:
    payment = str(args.transaction_id)
    event_rows = api.merchant_events(payment)
    attempt_rows = api.webhook_attempts(payment)
    events, events_left_out = _last(event_rows.items, MAX_MERCHANT_EVENTS)
    attempts, attempts_left_out = _last(attempt_rows.items, MAX_WEBHOOK_ATTEMPTS)
    return WebhookView(
        as_of=api.now(),
        events=events,
        attempts=attempts,
        events_by_status=_counts([event.status for event in event_rows.items]),
        failed_attempts=sum(not attempt.succeeded for attempt in attempt_rows.items),
        complete=event_rows.complete and attempt_rows.complete,
        omitted={"events": events_left_out, "attempts": attempts_left_out},
    )


class StatementSearchInput(ToolInput):
    reference: str | None = Field(
        default=None,
        min_length=1,
        max_length=140,
        description="The end-to-end id on the bank line, e.g. a batch payout reference.",
    )
    amount: Decimal | None = Field(
        default=None,
        gt=0,
        description="The unsigned line amount. For a payout credit use the batch's provider net"
        " (get_reconciliation_status), not the batch total: the bank credits net of the fee.",
    )
    amount_tolerance: Decimal = Field(
        default=Decimal(0),
        ge=0,
        description="Also accept lines whose amount differs from `amount` by at most this much,"
        " e.g. the provider fee when only the gross amount is known.",
    )
    currency: str | None = Field(default=None, pattern="^[A-Z]{3}$")
    booked_from: date | None = Field(default=None, description="Earliest booking date, inclusive.")
    booked_to: date | None = Field(default=None, description="Latest booking date, inclusive.")
    match_status: Literal["MATCHED", "SUSPENSE", "RETURN", "CLEARED"] | None = None

    @model_validator(mode="after")
    def _has_a_key(self) -> Self:
        if self.reference is None and self.amount is None:
            raise ValueError("give a reference, an amount, or both")
        if self.booked_from and self.booked_to and self.booked_from > self.booked_to:
            raise ValueError("booked_from is after booked_to")
        return self

    def matches(self, line: BankLine) -> bool:
        return (
            (self.amount is None or abs(line.amount - self.amount) <= self.amount_tolerance)
            and (self.currency is None or line.currency == self.currency)
            and (self.booked_from is None or line.booking_date >= self.booked_from)
            and (self.booked_to is None or line.booking_date <= self.booked_to)
        )

    def amount_match(self) -> str | None:
        if self.amount is None:
            return None
        if self.amount_tolerance == 0:
            return f"exactly {self.amount}"
        return f"{self.amount} within {self.amount_tolerance}"

    def may_fall_back(self) -> bool:
        return self.reference is not None and self.match_status in (None, "SUSPENSE")


class StatementSearch(ToolOutput):
    searched_by: list[str]
    fell_back_to_suspense: bool
    amount_match: str | None
    # "candidates" when only the SUSPENSE fallback ran with no amount: lines to check, not matches.
    found_as: Literal["matching", "candidates"]
    lines: list[BankLine]
    found: int
    lines_scanned: int
    complete: bool

    def summary(self) -> str:
        scope = "all lines read" if self.complete else "page cap reached, absence not proven"
        label = "matching" if self.found_as == "matching" else "candidate"
        text = f"{self.found} {label} line(s) of {self.lines_scanned} scanned ({scope})"
        if self.fell_back_to_suspense:
            text += "; reference not found, searched SUSPENSE lines"
        return text


def find_statement_lines(api: PayFlowApi, args: StatementSearchInput) -> StatementSearch:
    rows = _search(api, args, reference=args.reference, match_status=args.match_status)
    searched_by = [_describe(args, args.reference, args.match_status)]
    found = [line for line in rows.items if args.matches(line)]
    scanned, complete, fell_back = len(rows.items), rows.complete, False
    if not found and args.may_fall_back():
        # A credit booked under a wrong reference is never matched, so it waits in SUSPENSE.
        suspense = _search(api, args, reference=None, match_status="SUSPENSE")
        found = [line for line in suspense.items if args.matches(line)]
        scanned += len(suspense.items)
        complete = complete and suspense.complete
        fell_back = True
        searched_by.append("then " + _describe(args, None, "SUSPENSE"))
    return StatementSearch(
        searched_by=searched_by,
        fell_back_to_suspense=fell_back,
        amount_match=args.amount_match(),
        found_as="candidates" if fell_back and args.amount is None else "matching",
        lines=found[:MAX_STATEMENT_LINES],
        found=len(found),
        lines_scanned=scanned,
        complete=complete,
    )


def _search(
    api: PayFlowApi, args: StatementSearchInput, *, reference: str | None, match_status: str | None
) -> Rows[BankLine]:
    # PayFlow matches amounts exactly, so with a tolerance the amount is compared here instead.
    exact = args.amount if args.amount_tolerance == 0 else None
    return api.bank_lines(
        end_to_end_id=reference,
        match_status=match_status,
        amount=exact,
        booked_from=args.booked_from,
        booked_to=args.booked_to,
    )


def _describe(args: StatementSearchInput, reference: str | None, match_status: str | None) -> str:
    server = [
        f"endToEndId={reference}" if reference else "",
        f"status={match_status}" if match_status else "",
        f"amount={args.amount}" if args.amount is not None and args.amount_tolerance == 0 else "",
        f"bookedFrom={args.booked_from}" if args.booked_from else "",
        f"bookedTo={args.booked_to}" if args.booked_to else "",
    ]
    local = [
        f"amount {args.amount} within {args.amount_tolerance}" if args.amount_tolerance else "",
        f"currency={args.currency}" if args.currency else "",
    ]
    text = "PayFlow filters " + (", ".join(part for part in server if part) or "none")
    checked = ", ".join(part for part in local if part)
    return text + (f"; the agent checks {checked}" if checked else "")


BreakCategory = Literal[
    "MISSING_CREDIT",
    "PROVIDER_REFUSED_PAYOUT",
    "RETURNED_PAYOUT",
    "UNMATCHED_CREDIT",
    "UNMATCHED_DEBIT",
    "DUPLICATE_CREDIT",
    "AMOUNT_MISMATCH",
    "LATE_CREDIT",
    "PROVIDER_PAYOUT_MISMATCH",
    "MISSING_FROM_PROVIDER_REPORT",
    "UNKNOWN_PROVIDER_PAYOUT",
    "STATEMENT_CONFLICT",
]


class ReconciliationInput(ToolInput):
    transaction_id: UUID | None = Field(default=None, description="A payment intent id.")
    batch_id: UUID | None = Field(default=None, description="A settlement batch id.")
    break_category: BreakCategory | None = Field(
        default=None,
        description="List reconciliation breaks of this category instead, e.g. UNMATCHED_CREDIT"
        " for a bank credit nobody could match; each break names its bank_line_id.",
    )
    break_status: Literal["OPEN", "RESOLVED"] | None = Field(
        default=None, description="With break_category: only breaks in this status."
    )

    @model_validator(mode="after")
    def _exactly_one_subject(self) -> Self:
        subjects = [self.transaction_id, self.batch_id, self.break_category]
        if sum(subject is not None for subject in subjects) != 1:
            raise ValueError("give exactly one of transaction_id, batch_id and break_category")
        if self.break_status is not None and self.break_category is None:
            raise ValueError("break_status goes with break_category")
        return self


class ReconciliationView(ToolOutput):
    certainty: list[CertaintyStage] | None = None
    settlement_batch_ids: list[str] = Field(default_factory=list)
    batches: list[BatchCertainty] = Field(default_factory=list)
    omitted_batches: int = 0
    breaks: list[Break] | None = None
    breaks_complete: bool = True
    omitted_breaks: int = 0

    def summary(self) -> str:
        if self.breaks is not None:
            return self._breaks_summary(self.breaks)
        parts = []
        if self.certainty is not None:
            unknown = [stage.stage for stage in self.certainty if not stage.known]
            parts.append(f"not yet certain: {', '.join(unknown) or 'nothing'}")
        if not self.batches:
            parts.append("no settlement batch")
        for batch in self.batches:
            failed = sum(check.passed is False for check in batch.checks)
            open_breaks = sum(item.open for item in batch.breaks)
            parts.append(
                f"batch {batch.batch_id} {batch.payout_status}: {failed} failed check(s),"
                f" {open_breaks} open break(s)"
            )
        return "; ".join(parts)

    def _breaks_summary(self, breaks: list[Break]) -> str:
        total = len(breaks) + self.omitted_breaks
        with_line = sum(item.bank_line_id is not None for item in breaks)
        text = f"{total} break(s), {with_line} pointing at a bank line"
        return text if self.breaks_complete else text + " (page cap reached, more exist)"


def get_reconciliation_status(api: PayFlowApi, args: ReconciliationInput) -> ReconciliationView:
    if args.break_category is not None:
        rows = api.breaks(category=args.break_category, status=args.break_status)
        return ReconciliationView(
            breaks=rows.items[:MAX_BREAKS],
            breaks_complete=rows.complete,
            omitted_breaks=max(0, len(rows.items) - MAX_BREAKS),
        )
    if args.batch_id is not None:
        batch_id = str(args.batch_id)
        return ReconciliationView(
            settlement_batch_ids=[batch_id], batches=[api.batch_certainty(batch_id)]
        )
    assert args.transaction_id is not None
    case = api.case_file(str(args.transaction_id))
    batch_ids = list(dict.fromkeys(item.batch_id for item in case.settlement_items))
    return ReconciliationView(
        certainty=case.certainty,
        settlement_batch_ids=batch_ids,
        batches=[api.batch_certainty(batch_id) for batch_id in batch_ids[:MAX_BATCHES]],
        omitted_batches=max(0, len(batch_ids) - MAX_BATCHES),
    )


READ_TOOLS: tuple[Tool[Any, Any], ...] = (
    Tool(
        "get_transaction",
        "Read one payment's case file: state, amount, what it is waiting on, settlement"
        " certainty per stage, review cases, refunds, provider events, the ledger journal types,"
        " settlement batch ids and the recent audit timeline. Start here.",
        TransactionInput,
        get_transaction,
    ),
    Tool(
        "get_ledger_entries",
        "Read the double-entry journals for a payment (or a journal reference such as a"
        " settlement batch id), with each journal checked for balance and totals per account."
        " Optionally run PayFlow's ledger invariant check.",
        LedgerInput,
        get_ledger_entries,
    ),
    Tool(
        "get_outbox_events",
        "Read a payment's provider calls from PayFlow's outbox (refunds and reversals): status,"
        " attempts, next attempt time and last error. A call still PENDING with a lastError and"
        " several attempts has an unknown outcome and is being retried; NEEDS_REVIEW means the"
        " retries ran out and a person must decide.",
        TransactionInput,
        get_outbox_events,
    ),
    Tool(
        "get_webhook_deliveries",
        "Read the merchant webhook events for a payment with their delivery status, and every"
        " delivery attempt (status code or error, duration, destination host).",
        TransactionInput,
        get_webhook_deliveries,
    ),
    Tool(
        "find_statement_lines",
        "Search imported bank statement lines by end-to-end reference (a payout reference) and/or"
        " amount, currency and booking date range. When nothing carries the reference, it also"
        " searches SUSPENSE lines, where a credit with a wrong reference waits; without an amount"
        " those come back as candidates, not matches. Breaks say where to look"
        " (get_reconciliation_status with break_category): a MISSING_CREDIT break means the bank"
        " never credited the payout, and an open UNMATCHED_CREDIT break names the wrong-reference"
        " line by bank_line_id. `complete` false means not every line was read, so a missing line"
        " is not proven missing.",
        StatementSearchInput,
        find_statement_lines,
    ),
    Tool(
        "get_reconciliation_status",
        "Read three-way reconciliation (ledger, provider, bank) for a payment's settlement"
        " batches, or for one batch: payout status, each check, and its breaks. Or list"
        " reconciliation breaks by category (and status) across all batches: an open"
        " UNMATCHED_CREDIT break is a bank credit nobody matched, and names its bank_line_id.",
        ReconciliationInput,
        get_reconciliation_status,
    ),
)
