"""The read tools against responses recorded from PayFlow 9213724 (tests/fixtures/payflow)."""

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

from .fake_payflow import NOW, FakePayFlow, recorded, scenario

SOME_ID = "00000000-0000-4000-8000-000000000001"


def ok(outcome: ToolOutcome) -> Any:
    assert outcome.error is None, outcome.error
    json.dumps(outcome.content())
    return outcome.output


def error_kind(outcome: ToolOutcome) -> str:
    assert outcome.error is not None
    return outcome.error.kind


def payment(name: str) -> str:
    payment_id: str = scenario(name)["paymentIntentId"]
    return payment_id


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
    def test_held_payment(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        path = payflow.replay(recorded("open_review_case", "case_file"))
        view = ok(toolbox.run("get_transaction", {"transaction_id": payment("open_review_case")}))
        assert isinstance(view, TransactionView)
        assert payflow.paths() == [path]
        assert view.payment.state == "MANUAL_REVIEW"
        assert (
            view.attention.open_review_case_ids == scenario("open_review_case")["openReviewCaseIds"]
        )
        assert [case.reason for case in view.review_cases] == ["INVALID_STATE_TRANSITION"]
        assert "REQUIRE_REVERSAL" in view.review_cases[0].allowed_actions
        assert view.ledger_journal_types == ["CAPTURE"]
        assert len(view.settlement_batch_ids) == 1
        assert view.summary() == (
            f"payment MANUAL_REVIEW {view.payment.amount} IDR; needs action: yes;"
            " 1 open review case(s); certain up to PAID_OUT_BY_PROVIDER"
        )

    def test_keeps_only_the_newest_timeline_entries(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        envelope = recorded("open_review_case", "case_file")
        body = envelope["response"]["body"]
        entry = body["timeline"][-1]
        body["timeline"] = [{**entry, "sequenceNumber": n} for n in range(1, 26)]
        payflow.replay(envelope, body=body)
        view = ok(toolbox.run("get_transaction", {"transaction_id": payment("open_review_case")}))
        assert [event.sequence_number for event in view.timeline] == list(range(6, 26))
        assert view.omitted["timeline"] == 5

    def test_unknown_payment_is_not_found(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("common", "error_case_file_not_found")
        payflow.replay(envelope)
        missing = envelope["request"]["path"].split("/")[3]
        outcome = toolbox.run("get_transaction", {"transaction_id": missing})
        assert error_kind(outcome) == "not_found"
        assert "PAYMENT_INTENT_NOT_FOUND" in outcome.summary()

    def test_unexpected_shape_is_a_payflow_error(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        payflow.replay(recorded("open_review_case", "case_file"), body={"payment": {}})
        outcome = toolbox.run("get_transaction", {"transaction_id": payment("open_review_case")})
        assert error_kind(outcome) == "payflow_error"
        assert "unexpected response shape at payment" in outcome.summary()

    def test_a_body_that_is_not_json_is_a_payflow_error(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        payflow.replay(recorded("open_review_case", "case_file"), body="<html>")
        outcome = toolbox.run("get_transaction", {"transaction_id": payment("open_review_case")})
        assert error_kind(outcome) == "payflow_error"


class TestGetLedgerEntries:
    def test_journals_for_a_payment(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("settled_reconciled", "ledger_journals_by_payment")
        payflow.replay(envelope)
        view = ok(
            toolbox.run("get_ledger_entries", {"transaction_id": payment("settled_reconciled")})
        )
        assert isinstance(view, LedgerView)
        assert payflow.sent_recorded_query(envelope)
        assert [journal.type for journal in view.journals] == ["CAPTURE"]
        assert view.unbalanced_journal_ids == []
        assert sum(view.account_totals.values()) == 0
        assert view.summary() == "1 journal(s), 0 unbalanced"

    def test_flags_an_unbalanced_journal(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("settled_reconciled", "ledger_journals_by_payment")
        journals = envelope["response"]["body"]
        journals[0]["postings"][0]["amount"] += 1
        payflow.replay(envelope, body=journals)
        view = ok(
            toolbox.run("get_ledger_entries", {"transaction_id": payment("settled_reconciled")})
        )
        assert view.unbalanced_journal_ids == [journals[0]["id"]]

    def test_by_reference_with_invariants(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        journals = recorded("settled_reconciled", "ledger_journals_by_batch")
        payflow.replay(journals)
        payflow.replay(recorded("common", "ledger_invariants"))
        batch = scenario("settled_reconciled")["batchId"]
        arguments = {"reference": batch, "include_invariants": True}
        view = ok(toolbox.run("get_ledger_entries", arguments))
        assert payflow.sent_recorded_query(journals)
        assert {journal.type for journal in view.journals} >= {"PAYOUT"}
        assert view.invariants is not None
        assert view.invariants.healthy
        assert view.summary().endswith("invariants healthy (0 violation(s))")

    def test_amounts_keep_their_exact_digits(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        journals = json.dumps(
            recorded("settled_reconciled", "ledger_journals_by_payment")["response"]["body"]
        )
        first = json.loads(journals)[0]["postings"][0]["amount"]
        payflow.on("/api/ledger/journals", journals.replace(f"{first}", "12345678901234567.89", 1))
        outcome = toolbox.run(
            "get_ledger_entries", {"transaction_id": payment("settled_reconciled")}
        )
        view = ok(outcome)
        assert str(view.journals[0].postings[0].amount) == "12345678901234567.89"
        assert '"12345678901234567.89"' in json.dumps(outcome.content())

    @pytest.mark.parametrize("arguments", [{}, {"transaction_id": SOME_ID, "reference": "b-1"}])
    def test_needs_exactly_one_subject(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        outcome = toolbox.run("get_ledger_entries", arguments)
        assert error_kind(outcome) == "invalid_arguments"
        assert "exactly one" in outcome.summary()


class TestGetOutboxEvents:
    def test_unknown_outcome_refund(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("unknown_outcome", "outbox_by_payment")
        payflow.replay(envelope)
        view = ok(toolbox.run("get_outbox_events", {"transaction_id": payment("unknown_outcome")}))
        assert isinstance(view, OutboxView)
        assert payflow.sent_recorded_query(envelope)
        assert view.as_of == NOW
        assert view.complete
        assert view.by_status == {"PENDING": 1}
        assert view.summary().startswith(
            "1 provider call(s): 1 PENDING; latest REFUND PENDING after 2 attempt(s)"
            " (No response from provider"
        )

    def test_follows_pages_and_reports_an_incomplete_read(
        self, payflow: FakePayFlow, make_api: Callable[..., PayFlowApi]
    ) -> None:
        call = recorded("unknown_outcome", "outbox_by_payment")["response"]["body"][0]
        payflow.on("/api/outbox", [call], next_after="c1")
        payflow.on("/api/outbox", [{**call, "status": "SUCCEEDED"}], next_after="c2")
        toolbox = ToolBox(make_api(max_pages=2), READ_TOOLS)
        view = ok(toolbox.run("get_outbox_events", {"transaction_id": payment("unknown_outcome")}))
        assert view.by_status == {"PENDING": 1, "SUCCEEDED": 1}
        assert not view.complete
        assert payflow.params("/api/outbox")[1]["after"] == "c1"

    def test_no_calls(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.replay(recorded("settled_reconciled", "outbox_by_payment"))
        view = ok(
            toolbox.run("get_outbox_events", {"transaction_id": payment("settled_reconciled")})
        )
        assert view.summary() == "no provider calls"


class TestGetWebhookDeliveries:
    def test_failing_shop(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        events = recorded("failing_webhook", "events_by_payment")
        attempts = recorded("failing_webhook", "webhook_attempts_by_payment")
        payflow.replay(events)
        payflow.replay(attempts)
        outcome = toolbox.run(
            "get_webhook_deliveries", {"transaction_id": payment("failing_webhook")}
        )
        view = ok(outcome)
        assert isinstance(view, WebhookView)
        assert payflow.sent_recorded_query(events)
        assert payflow.sent_recorded_query(attempts)
        assert view.events_by_status == {"PENDING": 3}
        assert view.failed_attempts == 6
        assert view.summary() == (
            "3 event(s): 3 PENDING; 6 failed attempt(s), last 500 at http://localhost:8080"
        )
        assert "payload" not in json.dumps(outcome.content())

    def test_paged_attempts(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.replay(recorded("failing_webhook", "events_by_payment"))
        page = recorded("common", "webhook_attempts_page")
        payflow.replay(page)
        payflow.on("/api/webhook-attempts", [])
        view = ok(
            toolbox.run("get_webhook_deliveries", {"transaction_id": payment("failing_webhook")})
        )
        cursor = page["response"]["headers"]["x-next-after"]
        assert payflow.params("/api/webhook-attempts")[1]["after"] == cursor
        assert len(view.attempts) == 2
        assert view.complete


class TestFindStatementLines:
    def test_by_reference(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("settled_reconciled", "bank_lines_by_end_to_end_id")
        payflow.replay(envelope)
        reference = envelope["request"]["query"]["endToEndId"]
        view = ok(toolbox.run("find_statement_lines", {"reference": reference}))
        assert isinstance(view, StatementSearch)
        assert payflow.sent_recorded_query(envelope)
        assert [line.match_status for line in view.lines] == ["MATCHED"]
        assert view.searched_by == [f"PayFlow filters endToEndId={reference}"]
        assert not view.fell_back_to_suspense
        assert view.amount_match is None
        assert view.summary() == "1 matching line(s) of 1 scanned (all lines read)"

    def test_wrong_reference_falls_back_to_suspense(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        by_reference = recorded("unmatched_bank_line", "bank_lines_by_end_to_end_id")
        suspense = recorded("unmatched_bank_line", "bank_lines_suspense")
        provider = recorded("unmatched_bank_line", "three_way_batch")["response"]["body"][
            "provider"
        ]
        line = suspense["response"]["body"][0]
        reference = by_reference["request"]["query"]["endToEndId"]

        def search(**arguments: Any) -> StatementSearch:
            payflow.routes.clear()
            payflow.requests.clear()
            payflow.replay(by_reference)
            payflow.replay(suspense)
            view: StatementSearch = ok(
                toolbox.run("find_statement_lines", {"reference": reference, **arguments})
            )
            return view

        net = search(amount=str(provider["net"]), booked_from=line["bookingDate"])
        assert net.fell_back_to_suspense
        assert net.found_as == "matching"
        assert net.found == 1
        assert net.lines[0].id == line["id"]
        assert net.amount_match == f"exactly {provider['net']}"
        booked = line["bookingDate"]
        filters = f"amount={provider['net']}, bookedFrom={booked}"
        assert net.searched_by == [
            f"PayFlow filters endToEndId={reference}, {filters}",
            f"then PayFlow filters status=SUSPENSE, {filters}",
        ]
        assert net.summary().endswith("reference not found, searched SUSPENSE lines")
        assert payflow.sent_recorded_query(suspense)
        fallback_query = payflow.params("/api/bank/lines")[1]
        assert fallback_query["amount"] == str(provider["net"])
        assert fallback_query["bookedFrom"] == booked

        gross = str(provider["net"] + provider["fee"])
        assert search(amount=gross).found == 0
        within_fee = search(amount=gross, amount_tolerance=str(provider["fee"]))
        assert within_fee.found == 1
        assert within_fee.amount_match == f"{gross} within {provider['fee']}"
        assert "amount" not in payflow.params("/api/bank/lines")[1]
        assert within_fee.searched_by[1] == (
            f"then PayFlow filters status=SUSPENSE; the agent checks amount {gross}"
            f" within {provider['fee']}"
        )

    def test_fallback_without_an_amount_lists_candidates(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        by_reference = recorded("unmatched_bank_line", "bank_lines_by_end_to_end_id")
        payflow.replay(by_reference)
        payflow.replay(recorded("unmatched_bank_line", "bank_lines_suspense"))
        reference = by_reference["request"]["query"]["endToEndId"]
        view = ok(toolbox.run("find_statement_lines", {"reference": reference}))
        assert view.fell_back_to_suspense
        assert view.found_as == "candidates"
        assert view.found == 1
        assert view.summary().startswith("1 candidate line(s) of 1 scanned")

    def test_no_fallback_for_another_status(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("unmatched_bank_line", "bank_lines_by_end_to_end_id")
        payflow.replay(envelope)
        reference = envelope["request"]["query"]["endToEndId"]
        arguments = {"reference": reference, "match_status": "MATCHED"}
        view = ok(toolbox.run("find_statement_lines", arguments))
        assert not view.fell_back_to_suspense
        assert len(payflow.requests) == 1

    def test_by_amount_and_date(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        envelope = recorded("unmatched_bank_line", "bank_lines_suspense")
        payflow.replay(envelope)
        line = envelope["response"]["body"][0]
        arguments = {
            "amount": str(line["amount"]),
            "currency": line["currency"],
            "booked_from": line["bookingDate"],
            "booked_to": line["bookingDate"],
            "match_status": "SUSPENSE",
        }
        view = ok(toolbox.run("find_statement_lines", arguments))
        assert payflow.sent_recorded_query(envelope)
        assert view.found == 1
        [query] = payflow.params("/api/bank/lines")
        assert query["amount"] == str(line["amount"])
        assert query["bookedFrom"] == query["bookedTo"] == line["bookingDate"]
        assert view.searched_by[0].endswith(f"; the agent checks currency={line['currency']}")
        later = {**arguments, "booked_from": "2027-01-01", "booked_to": "2027-01-31"}
        assert ok(toolbox.run("find_statement_lines", later)).found == 0

    def test_incomplete_search_does_not_prove_absence(
        self, payflow: FakePayFlow, make_api: Callable[..., PayFlowApi]
    ) -> None:
        lines = recorded("unmatched_bank_line", "bank_lines_by_statement")["response"]["body"]
        payflow.on("/api/bank/lines", lines, next_after="more")
        toolbox = ToolBox(make_api(max_pages=1), READ_TOOLS)
        view = ok(toolbox.run("find_statement_lines", {"amount": "1.00"}))
        assert view.summary() == (
            f"0 matching line(s) of {len(lines)} scanned (page cap reached, absence not proven)"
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
            {"amount": "5", "amount_tolerance": "-1"},
        ],
    )
    def test_rejects_bad_searches(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        assert error_kind(toolbox.run("find_statement_lines", arguments)) == "invalid_arguments"


class TestGetReconciliationStatus:
    def test_reconciled_payment(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        case = payflow.replay(recorded("settled_reconciled", "case_file"))
        batch = payflow.replay(recorded("settled_reconciled", "three_way_batch"))
        arguments = {"transaction_id": payment("settled_reconciled")}
        view = ok(toolbox.run("get_reconciliation_status", arguments))
        assert isinstance(view, ReconciliationView)
        assert payflow.paths() == [case, batch]
        assert view.batches[0].payout_status == "LANDED"
        batch_id = scenario("settled_reconciled")["batchId"]
        assert view.summary() == (
            f"not yet certain: nothing; batch {batch_id} LANDED: 0 failed check(s), 0 open break(s)"
        )

    def test_payout_not_landed(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        payflow.replay(recorded("unmatched_bank_line", "case_file"))
        payflow.replay(recorded("unmatched_bank_line", "three_way_batch"))
        arguments = {"transaction_id": payment("unmatched_bank_line")}
        view = ok(toolbox.run("get_reconciliation_status", arguments))
        assert view.summary().startswith("not yet certain: LANDED_IN_BANK, RECONCILED; batch")
        assert view.batches[0].payout_status == "IN_TRANSIT"
        assert [check.passed for check in view.batches[0].checks][-1] is None

    def test_for_a_batch(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        batch = payflow.replay(recorded("settled_reconciled", "three_way_batch"))
        batch_id = scenario("settled_reconciled")["batchId"]
        view = ok(toolbox.run("get_reconciliation_status", {"batch_id": batch_id}))
        assert payflow.paths() == [batch]
        assert view.certainty is None

    def test_payment_without_a_batch(self, payflow: FakePayFlow, toolbox: ToolBox) -> None:
        case = payflow.replay(recorded("failing_webhook", "case_file"))
        arguments = {"transaction_id": payment("failing_webhook")}
        view = ok(toolbox.run("get_reconciliation_status", arguments))
        assert payflow.paths() == [case]
        assert view.summary().endswith("no settlement batch")

    def test_open_unmatched_credit_breaks_name_their_bank_line(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        envelope = recorded("unmatched_bank_line", "breaks_open")
        payflow.replay(envelope)
        arguments = {"break_category": "UNMATCHED_CREDIT", "break_status": "OPEN"}
        view = ok(toolbox.run("get_reconciliation_status", arguments))
        assert payflow.sent_recorded_query(envelope)
        assert payflow.params("/api/reconciliation/breaks")[0]["category"] == "UNMATCHED_CREDIT"
        assert view.breaks is not None
        suspense_lines = scenario("unmatched_bank_line")["suspenseLineIds"]
        assert [item.bank_line_id for item in view.breaks] == suspense_lines
        assert view.breaks[0].allowed_actions == ["ASSIGN_TO_BATCH"]
        assert view.summary() == "1 break(s), 1 pointing at a bank line"

    def test_batch_breaks_carry_their_bank_line(
        self, payflow: FakePayFlow, toolbox: ToolBox
    ) -> None:
        envelope = recorded("unmatched_bank_line", "three_way_batch")
        body = envelope["response"]["body"]
        body["breaks"] = [
            {**recorded("unmatched_bank_line", "breaks_open")["response"]["body"][0], "open": True}
        ]
        payflow.replay(envelope, body=body)
        batch = scenario("unmatched_bank_line")["batchId"]
        view = ok(toolbox.run("get_reconciliation_status", {"batch_id": batch}))
        assert (
            view.batches[0].breaks[0].bank_line_id
            == scenario("unmatched_bank_line")["suspenseLineIds"][0]
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            {"transaction_id": SOME_ID, "break_category": "UNMATCHED_CREDIT"},
            {"batch_id": SOME_ID, "break_status": "OPEN"},
            {"break_status": "OPEN"},
            {"break_category": "NOT_A_CATEGORY"},
        ],
    )
    def test_rejects_mixed_or_bad_break_filters(
        self, toolbox: ToolBox, arguments: dict[str, Any]
    ) -> None:
        outcome = toolbox.run("get_reconciliation_status", arguments)
        assert error_kind(outcome) == "invalid_arguments"

    @pytest.mark.parametrize("arguments", [{}, {"transaction_id": SOME_ID, "batch_id": SOME_ID}])
    def test_needs_exactly_one_subject(self, toolbox: ToolBox, arguments: dict[str, Any]) -> None:
        outcome = toolbox.run("get_reconciliation_status", arguments)
        assert error_kind(outcome) == "invalid_arguments"
        assert "exactly one" in outcome.summary()


def test_outbox_description_names_the_unknown_outcome_signal() -> None:
    [tool] = [tool for tool in READ_TOOLS if tool.name == "get_outbox_events"]
    assert "PENDING with a lastError" in tool.description
    assert "unknown outcome (NEEDS_REVIEW)" not in tool.description
