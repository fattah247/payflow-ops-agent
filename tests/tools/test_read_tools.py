import json
from collections.abc import Callable
from typing import Any

import pytest

from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import (
    READ_TOOLS,
    LedgerView,
    OutboxView,
    ReconciliationView,
    StatementSearch,
    TransactionView,
    WebhookView,
)
from payflow_ops_agent.tools.registry import ToolBox, ToolOutcome

from .fake_payflow import BATCH, NOW, PAYMENT, FakePayFlow, fixture, fixture_text

CASE_FILE = f"/api/payment-intents/{PAYMENT}/case-file"


def ok(outcome: ToolOutcome) -> Any:
    assert outcome.error is None, outcome.error
    json.dumps(outcome.content())
    return outcome.output


def error_kind(outcome: ToolOutcome) -> str:
    assert outcome.error is not None
    return outcome.error.kind


def test_read_tools_are_unique_read_only_and_described() -> None:
    names = [tool.name for tool in READ_TOOLS]
    assert names == [
        "get_transaction",
        "get_ledger_entries",
        "get_outbox_events",
        "get_webhook_deliveries",
        "find_statement_lines",
        "get_reconciliation_status",
    ]
    for tool in READ_TOOLS:
        assert not tool.writes
        assert len(tool.description) > 40
        assert tool.input_schema()["additionalProperties"] is False


class TestGetTransaction:
    def test_reads_the_case_file(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on(CASE_FILE, fixture_text("case-file.json"))
        view = ok(toolbox.run("get_transaction", {"transaction_id": PAYMENT}))
        assert isinstance(view, TransactionView)
        assert payflow.paths() == [CASE_FILE]
        assert view.payment.state == "MANUAL_REVIEW"
        assert view.attention.open_review_case_ids == ["c3d4e5f6-a7b8-4c9d-8e0f-1a2b3c4d5e6f"]
        assert view.provider_calls_by_status == {"NEEDS_REVIEW": 1}
        assert view.settlement_batch_ids == [BATCH]
        assert view.ledger_journal_types == ["CAPTURE"]
        assert view.review_cases[0].reason == "PROVIDER_OUTCOME_UNKNOWN"
        assert view.summary() == (
            "payment MANUAL_REVIEW 150000.00 IDR; needs action: yes;"
            " 1 open review case(s); certain up to PAID_OUT_BY_PROVIDER"
        )

    def test_keeps_only_the_newest_timeline_entries(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        case = fixture("case-file.json")
        entry = case["timeline"][-1]
        case["timeline"] = [{**entry, "sequenceNumber": n} for n in range(1, 26)]
        payflow.on(CASE_FILE, case)
        view = ok(toolbox.run("get_transaction", {"transaction_id": PAYMENT}))
        assert [event.sequence_number for event in view.timeline] == list(range(6, 26))
        assert view.omitted == {"provider_events": 0, "timeline": 5}

    def test_unknown_payment_is_not_found(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on(CASE_FILE, fixture("not-found.json"), status=404)
        outcome = toolbox.run("get_transaction", {"transaction_id": PAYMENT})
        assert error_kind(outcome) == "not_found"
        assert "PAYMENT_INTENT_NOT_FOUND" in outcome.summary()

    def test_unexpected_shape_is_a_payflow_error(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        payflow.on(CASE_FILE, {"payment": {"id": PAYMENT}})
        outcome = toolbox.run("get_transaction", {"transaction_id": PAYMENT})
        assert error_kind(outcome) == "payflow_error"
        assert "unexpected response shape" in outcome.summary()


class TestGetLedgerEntries:
    def test_journals_for_a_payment(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/ledger/journals", fixture_text("journals.json"))
        view = ok(toolbox.run("get_ledger_entries", {"transaction_id": PAYMENT}))
        assert isinstance(view, LedgerView)
        assert payflow.params("/api/ledger/journals") == [{"paymentIntentId": PAYMENT}]
        assert view.journals[0].balanced
        assert view.unbalanced_journal_ids == []
        assert {k: str(v) for k, v in view.account_totals.items()} == {
            "merchant_payable:merchant-a IDR": "-150000.00",
            "provider_receivable IDR": "150000.00",
        }
        assert view.invariants is None
        assert view.summary() == "1 journal(s), 0 unbalanced"

    def test_flags_an_unbalanced_journal(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        journals = fixture("journals.json")
        journals[0]["postings"][1]["amount"] = -140000.00
        payflow.on("/api/ledger/journals", journals)
        view = ok(toolbox.run("get_ledger_entries", {"transaction_id": PAYMENT}))
        assert view.unbalanced_journal_ids == [journals[0]["id"]]

    def test_by_reference_with_invariants(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/ledger/journals", [])
        payflow.on("/api/ledger/invariants", fixture("invariants.json"))
        view = ok(
            toolbox.run("get_ledger_entries", {"reference": BATCH, "include_invariants": True})
        )
        assert payflow.params("/api/ledger/journals") == [{"reference": BATCH}]
        assert view.invariants is not None
        assert view.invariants.violations[0].kind == "MERCHANT_BALANCE_MISMATCH"
        assert view.summary() == "0 journal(s), 0 unbalanced; invariants violated (1 violation(s))"

    @pytest.mark.parametrize("arguments", [{}, {"transaction_id": PAYMENT, "reference": BATCH}])
    def test_needs_exactly_one_subject(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        assert error_kind(toolbox.run("get_ledger_entries", arguments)) == "invalid_arguments"


class TestGetOutboxEvents:
    def test_reads_the_payments_provider_calls(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        payflow.on("/api/outbox", fixture("outbox.json"))
        view = ok(toolbox.run("get_outbox_events", {"transaction_id": PAYMENT}))
        assert isinstance(view, OutboxView)
        assert payflow.params("/api/outbox") == [{"limit": "100", "paymentIntentId": PAYMENT}]
        assert view.as_of == NOW
        assert view.complete
        assert view.summary() == (
            "1 provider call(s): 1 NEEDS_REVIEW; latest REVERSAL NEEDS_REVIEW after 5 attempt(s)"
            " (No response from provider: read timed out)"
        )

    def test_follows_pages_and_reports_an_incomplete_read(
        self, payflow: FakePayFlow, make_api: Callable[..., PayFlowApi]
    ) -> None:
        call = fixture("outbox.json")[0]
        payflow.on("/api/outbox", [call], next_after="c1")
        payflow.on("/api/outbox", [{**call, "status": "SUCCEEDED"}], next_after="c2")
        toolbox = ToolBox(make_api(max_pages=2), READ_TOOLS)
        view = ok(toolbox.run("get_outbox_events", {"transaction_id": PAYMENT}))
        assert view.by_status == {"NEEDS_REVIEW": 1, "SUCCEEDED": 1}
        assert not view.complete
        assert payflow.params("/api/outbox")[1]["after"] == "c1"

    def test_no_calls(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/outbox", [])
        view = ok(toolbox.run("get_outbox_events", {"transaction_id": PAYMENT}))
        assert view.summary() == "no provider calls"


class TestGetWebhookDeliveries:
    def test_events_and_attempts(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/events", fixture("events.json"))
        payflow.on("/api/webhook-attempts", fixture("webhook-attempts.json"))
        outcome = toolbox.run("get_webhook_deliveries", {"transaction_id": PAYMENT})
        view = ok(outcome)
        assert isinstance(view, WebhookView)
        assert view.events_by_status == {"DELIVERED": 1, "PENDING": 1}
        assert view.failed_attempts == 3
        assert view.complete
        assert view.summary() == (
            "2 event(s): 1 DELIVERED, 1 PENDING; 3 failed attempt(s),"
            " last connect timed out at https://shop.example:8443"
        )
        assert "payload" not in json.dumps(outcome.content())


class TestFindStatementLines:
    def test_by_amount_filters_in_the_agent(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/bank/lines", fixture("bank-lines.json"))
        view = ok(toolbox.run("find_statement_lines", {"amount": "149550.00", "currency": "IDR"}))
        assert isinstance(view, StatementSearch)
        assert payflow.params("/api/bank/lines") == [{"limit": "100"}]
        assert view.matching == 2
        assert view.lines_scanned == 3
        assert "filtered by the agent" in view.searched_by
        assert view.summary() == "2 matching line(s) of 3 scanned (all lines read)"

    def test_date_range_narrows(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on("/api/bank/lines", fixture("bank-lines.json"))
        args = {"amount": 149550, "booked_from": "2026-12-15", "booked_to": "2026-12-31"}
        view = ok(toolbox.run("find_statement_lines", args))
        assert [line.booking_date.isoformat() for line in view.lines] == ["2026-12-18"]

    def test_by_reference_uses_payflows_filter(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        payflow.on("/api/bank/lines", [])
        args = {"reference": f"PAYOUT-{BATCH}", "match_status": "MATCHED"}
        view = ok(toolbox.run("find_statement_lines", args))
        assert payflow.params("/api/bank/lines") == [
            {"limit": "100", "endToEndId": f"PAYOUT-{BATCH}", "status": "MATCHED"}
        ]
        assert view.matching == 0
        assert view.complete

    def test_incomplete_search_does_not_prove_absence(
        self, payflow: FakePayFlow, make_api: Callable[..., PayFlowApi]
    ) -> None:
        payflow.on("/api/bank/lines", fixture("bank-lines.json"), next_after="more")
        toolbox = ToolBox(make_api(max_pages=1), READ_TOOLS)
        view = ok(toolbox.run("find_statement_lines", {"amount": "1.00"}))
        assert (
            view.summary()
            == "0 matching line(s) of 3 scanned (page cap reached, absence not proven)"
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"currency": "IDR"},
            {"amount": "-5"},
            {"amount": "5", "currency": "idr"},
            {"amount": "5", "booked_from": "2026-12-20", "booked_to": "2026-12-01"},
            {"reference": "x", "match_status": "UNMATCHED"},
        ],
    )
    def test_rejects_bad_searches(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        assert error_kind(toolbox.run("find_statement_lines", arguments)) == "invalid_arguments"


class TestGetReconciliationStatus:
    BATCH_PATH = f"/api/reconciliation/three-way/batches/{BATCH}"

    def test_for_a_payment(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on(CASE_FILE, fixture("case-file.json"))
        payflow.on(self.BATCH_PATH, fixture("batch-certainty.json"))
        view = ok(toolbox.run("get_reconciliation_status", {"transaction_id": PAYMENT}))
        assert isinstance(view, ReconciliationView)
        assert payflow.paths() == [CASE_FILE, self.BATCH_PATH]
        assert view.batches[0].payout_reference == f"PAYOUT-{BATCH}"
        assert view.summary() == (
            "not yet certain: LANDED_IN_BANK, RECONCILED;"
            f" batch {BATCH} SENT: 1 failed check(s), 1 open break(s)"
        )

    def test_for_a_batch(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.on(self.BATCH_PATH, fixture("batch-certainty.json"))
        view = ok(toolbox.run("get_reconciliation_status", {"batch_id": BATCH}))
        assert payflow.paths() == [self.BATCH_PATH]
        assert view.certainty is None

    def test_payment_without_a_batch(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        case = fixture("case-file.json")
        case["settlementItems"] = []
        payflow.on(CASE_FILE, case)
        view = ok(toolbox.run("get_reconciliation_status", {"transaction_id": PAYMENT}))
        assert payflow.paths() == [CASE_FILE]
        assert view.summary().endswith("no settlement batch")

    @pytest.mark.parametrize("arguments", [{}, {"transaction_id": PAYMENT, "batch_id": BATCH}])
    def test_needs_exactly_one_subject(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        outcome = toolbox.run("get_reconciliation_status", arguments)
        assert error_kind(outcome) == "invalid_arguments"


def test_amounts_keep_their_exact_digits(payflow: FakePayFlow, toolbox: ToolBox) -> None:
    journals = fixture_text("journals.json").replace("150000.00", "12345678901234567.89")
    payflow.on("/api/ledger/journals", journals)
    outcome = toolbox.run("get_ledger_entries", {"transaction_id": PAYMENT})
    view = ok(outcome)
    assert str(view.journals[0].postings[0].amount) == "12345678901234567.89"
    assert '"12345678901234567.89"' in json.dumps(outcome.content())


def test_a_body_that_is_not_json_is_a_payflow_error(payflow: FakePayFlow, toolbox: ToolBox) -> None:
    payflow.on(CASE_FILE, "<html>")
    outcome = toolbox.run("get_transaction", {"transaction_id": PAYMENT})
    assert error_kind(outcome) == "payflow_error"
