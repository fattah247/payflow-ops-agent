"""PayFlow's read endpoints as typed calls. Only endpoints listed in docs/payflow-gaps.md."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal

from pydantic import BaseModel, TypeAdapter, ValidationError

from payflow_ops_agent.payflow_client import (
    Params,
    PayFlowClient,
    PayFlowProtocolError,
    PayFlowResponse,
    api_path,
)
from payflow_ops_agent.tools.payflow_models import (
    BankLine,
    BatchCertainty,
    Break,
    CaseFile,
    InvariantReport,
    Journal,
    MerchantEvent,
    OutboxCommand,
    PaymentIntent,
    ReviewCase,
    WebhookAttempt,
)

DEFAULT_PAGE_SIZE = 100
DEFAULT_MAX_PAGES = 5


class PayFlowGapError(Exception):
    """PAYFLOW GAP: the agent needs data PayFlow has no endpoint for (docs/payflow-gaps.md)."""


@dataclass(frozen=True)
class Proposal:
    case: ReviewCase
    status: int
    replayed: bool


@dataclass(frozen=True)
class Rows[M: BaseModel]:
    """A paged list read up to the page cap. `complete` is False when more rows exist."""

    items: list[M]
    complete: bool


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PayFlowApi:
    def __init__(
        self,
        client: PayFlowClient,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        page_size: int = DEFAULT_PAGE_SIZE,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._client = client
        self._max_pages = max_pages
        self._page_size = page_size
        self._clock = clock

    def now(self) -> datetime:
        return self._clock()

    def find_payment(self, *, merchant_id: str, merchant_reference: str) -> PaymentIntent:
        """The one payment a merchant reference names; evals find payments this way, not by id."""
        params = {"merchantId": merchant_id, "merchantReference": merchant_reference}
        rows = self._many(PaymentIntent, api_path("payment-intents"), params)
        if len(rows.items) != 1:
            raise LookupError(
                f"{merchant_id}/{merchant_reference} names {len(rows.items)} payments, not one"
            )
        return rows.items[0]

    def case_file(self, payment_intent_id: str) -> CaseFile:
        return self._one(CaseFile, api_path("payment-intents", payment_intent_id, "case-file"))

    def journals(
        self, *, payment_intent_id: str | None = None, reference: str | None = None
    ) -> list[Journal]:
        if (payment_intent_id is None) == (reference is None):
            raise ValueError("pass exactly one of payment_intent_id and reference")
        params = {"paymentIntentId": payment_intent_id, "reference": reference}
        return self._one(list[Journal], api_path("ledger", "journals"), params)

    def ledger_invariants(self) -> InvariantReport:
        return self._one(InvariantReport, api_path("ledger", "invariants"))

    def provider_calls(self, payment_intent_id: str) -> Rows[OutboxCommand]:
        return self._many(OutboxCommand, api_path("outbox"), {"paymentIntentId": payment_intent_id})

    def merchant_events(self, payment_intent_id: str) -> Rows[MerchantEvent]:
        return self._many(MerchantEvent, api_path("events"), {"paymentIntentId": payment_intent_id})

    def webhook_attempts(self, payment_intent_id: str) -> Rows[WebhookAttempt]:
        params = {"paymentIntentId": payment_intent_id}
        return self._many(WebhookAttempt, api_path("webhook-attempts"), params)

    def bank_lines(
        self,
        *,
        end_to_end_id: str | None = None,
        match_status: str | None = None,
        amount: Decimal | None = None,
        booked_from: date | None = None,
        booked_to: date | None = None,
    ) -> Rows[BankLine]:
        params = {
            "endToEndId": end_to_end_id,
            "status": match_status,
            "amount": None if amount is None else str(amount),
            "bookedFrom": None if booked_from is None else booked_from.isoformat(),
            "bookedTo": None if booked_to is None else booked_to.isoformat(),
        }
        return self._many(BankLine, api_path("bank", "lines"), params)

    def breaks(self, *, category: str | None, status: str | None) -> Rows[Break]:
        params = {"category": category, "status": status}
        return self._many(Break, api_path("reconciliation", "breaks"), params)

    def request_reversal(
        self, payment_intent_id: str, *, note: str, idempotency_key: str
    ) -> Proposal:
        """The agent's one write: a maker proposal on the held payment's review case.

        PayFlow answers 202 with the case AWAITING_APPROVAL, or replays that answer for the same
        key; a different operator approves or rejects it. Nothing moves money here.
        """
        path = api_path("payment-intents", payment_intent_id, "reversal-requests")
        response = self._client.post(path, {"note": note}, idempotency_key=idempotency_key)
        case = _parse(TypeAdapter(ReviewCase), response, path, method="POST")
        return Proposal(case=case, status=response.status, replayed=response.replayed)

    def batch_certainty(self, batch_id: str) -> BatchCertainty:
        path = api_path("reconciliation", "three-way", "batches", batch_id)
        return self._one(BatchCertainty, path)

    def _one[T](self, shape: type[T], path: str, params: Params | None = None) -> T:
        response = self._client.get(path, params)
        return _parse(TypeAdapter(shape), response, path)

    def _many[M: BaseModel](
        self, model: type[M], path: str, params: Params | None = None
    ) -> Rows[M]:
        adapter = TypeAdapter(list[model])  # type: ignore[valid-type]
        items: list[M] = []
        query: dict[str, str | int | None] = {"limit": self._page_size, **(params or {})}
        last: PayFlowResponse | None = None
        for page in self._client.get_pages(path, query, max_pages=self._max_pages):
            items.extend(_parse(adapter, page, path))
            last = page
        return Rows(items=items, complete=last is None or last.next_after is None)


def _parse[T](
    adapter: TypeAdapter[T], response: PayFlowResponse, path: str, *, method: str = "GET"
) -> T:
    def protocol_error(message: str) -> PayFlowProtocolError:
        return PayFlowProtocolError(
            message,
            method=method,
            path=path,
            status=response.status,
            request_id=response.request_id,
        )

    # json with Decimal keeps amounts exact; pydantic's own JSON parser goes through float.
    try:
        body = json.loads(response.raw, parse_float=Decimal)
    except ValueError as exc:
        raise protocol_error(f"response is not JSON: {exc}") from exc
    try:
        return adapter.validate_python(body)
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "body"
        raise protocol_error(f"unexpected response shape at {where}: {first['msg']}") from exc
