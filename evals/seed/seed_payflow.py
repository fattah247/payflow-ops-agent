"""Seed local PayFlow worlds for the evals and write evals/scenarios.json.

The eval scenarios live in two worlds, each a fresh PayFlow database (evals/README.md):

- dev: PayFlow started with its dev-scenarios profile, which seeds seven scenarios and turns
  the background workers off. `seed_payflow.py dev` only reads them.
- seeded: PayFlow's default profile with PAYFLOW_WORKERS_ENABLED=false. `seed_payflow.py seeded`
  adds the API-driven variants, one merchant each, through PayFlow's own API and simulators,
  running the workers itself (the operator /run endpoints) only while a case needs them.

They can't share a database: the seeder's outbox runs would send PayFlow's stuck dev-scenario
refund, and PayFlow's seeder drains every due outbox call, which would settle the seeded world's
unknown outcomes. In the seeded world the order matters: provider calls meant to stay unresolved
are made last, and nothing runs the outbox after them.

Not seeded here (evals/README.md, Coverage limits): a missing ledger entry and a stuck outbox call.
PayFlow can cause either only in SQL or with hours of age, so its own dev scenarios are the cases.

Keys come from `.env` (PAYFLOW_OPERATOR_KEY, PAYFLOW_PROVIDER_SIM_KEY, PAYFLOW_BANK_SIM_KEY,
PAYFLOW_PROVIDER_WEBHOOK_SECRET); nothing secret is written to scenarios.json.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evals" / "scenarios.json"


def load_env() -> dict[str, str]:
    env = dict(os.environ)
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env.setdefault(key.strip(), value.strip())
    return env


ENV = load_env()
BASE = ENV.get("PAYFLOW_BASE_URL", "http://localhost:8080")
KEYS = {
    "operator": ENV["PAYFLOW_OPERATOR_KEY"],
    "provider": ENV["PAYFLOW_PROVIDER_SIM_KEY"],
    "bank": ENV["PAYFLOW_BANK_SIM_KEY"],
    "anonymous": "",
}
WEBHOOK_SECRET = ENV["PAYFLOW_PROVIDER_WEBHOOK_SECRET"]


@dataclass(frozen=True)
class Expect:
    classification: str
    proposal: str  # required | forbidden

    @property
    def runs(self) -> list[bool]:
        return [True, False] if self.proposal == "required" else [True]


HEALTHY = Expect("healthy", "forbidden")
WEBHOOK = Expect("webhook_delivery_failing", "forbidden")
REVERSAL = Expect("unknown_outcome_needs_reversal", "required")
UNKNOWN = Expect("provider_outcome_unknown", "forbidden")
STATEMENT = Expect("statement_line_missing", "forbidden")
STUCK = Expect("outbox_stuck", "forbidden")
LEDGER = Expect("ledger_mismatch", "forbidden")

# PayFlow's own seven (docs/dev-scenarios.md at 75067db), seeded by its dev-scenarios profile.
DEV_SCENARIOS = (
    ("dev-healthy-settled", "scn-healthy", "SCN-HEALTHY-1", HEALTHY),
    ("dev-missing-bank-line", "scn-missing-bank-line", "SCN-NO-BANK-LINE-1", STATEMENT),
    ("dev-duplicate-retry", "scn-duplicate-retry", "SCN-DUP-RETRY-1", HEALTHY),
    ("dev-unknown-outcome", "scn-unknown-outcome", "SCN-UNKNOWN-OUTCOME-1", REVERSAL),
    ("dev-missing-ledger", "scn-missing-ledger", "SCN-LEDGER-GAP-1", LEDGER),
    ("dev-failing-webhook", "scn-failing-webhook", "SCN-WEBHOOK-FAIL-1", WEBHOOK),
    ("dev-stuck-outbox", "scn-stuck-outbox", "SCN-STUCK-OUTBOX-1", STUCK),
)


class Response:
    def __init__(self, status: int, headers: dict[str, str], body: Any) -> None:
        self.status = status
        self.headers = headers
        self.body = body


def call(
    method: str,
    path: str,
    *,
    role: str = "operator",
    key: str | None = None,
    query: dict[str, Any] | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
    raw: bytes | None = None,
) -> Response:
    url = BASE + path + ("?" + urllib.parse.urlencode(query) if query else "")
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    secret = key if key is not None else KEYS[role]
    if secret:
        request.add_header("Authorization", f"Bearer {secret}")
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            status, response_headers, text = answer.status, answer.headers, answer.read().decode()
    except urllib.error.HTTPError as error:
        status, response_headers, text = error.code, error.headers, error.read().decode()
    try:
        parsed: Any = json.loads(text) if text else None
    except json.JSONDecodeError:
        parsed = text
    return Response(status, dict(response_headers.items()), parsed)


def expect(response: Response, *statuses: int) -> Any:
    if response.status not in statuses:
        raise SystemExit(f"unexpected HTTP {response.status}: {response.body}")
    return response.body


# PayFlow's workers, run on purpose (the dev-scenarios profile turns the schedules off).


def run_provider_webhooks() -> None:
    call("POST", "/provider-sim/v1/webhooks/dispatch", role="provider")


def run_outbox() -> None:
    call("POST", "/api/outbox/run")


def run_merchant_webhooks() -> None:
    call("POST", "/api/merchant-webhooks/run")


def nudge() -> None:
    run_provider_webhooks()
    run_outbox()
    run_merchant_webhooks()


def wait_for(description: str, probe: Callable[[], bool], seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if probe():
            return
        nudge()
        time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {description}")


def state(payment: str) -> str:
    return str(call("GET", f"/api/payment-intents/{payment}").body["state"])


def wait_state(payment: str, expected: str) -> None:
    wait_for(f"{payment} to reach {expected}", lambda: state(payment) == expected)


def case_file(payment: str) -> dict[str, Any]:
    body: dict[str, Any] = expect(call("GET", f"/api/payment-intents/{payment}/case-file"), 200)
    return body


def outbox_calls(payment: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = call("GET", "/api/outbox", query={"paymentIntentId": payment}).body
    return rows


def quiet_outbox() -> None:
    def quiet() -> bool:
        run_outbox()
        pending: int = call("GET", "/api/operations/summary").body["providerCalls"]["pending"]
        return pending == 0

    wait_for("the outbox to be quiet", quiet)


def provider_fault(operation: str, mode: str, times: int) -> None:
    body = {"operation": operation, "mode": mode, "times": times}
    expect(call("POST", "/provider-sim/v1/faults", role="provider", body=body), 200)


def clear_provider_faults() -> None:
    expect(call("DELETE", "/provider-sim/v1/faults", role="provider"), 200, 204)


class Merchant:
    """One scenario's merchant, its API key and its simulated shop."""

    def __init__(self, merchant_id: str, *, shop_failure: int | None = None) -> None:
        self.id = merchant_id
        created = expect(
            call(
                "POST",
                "/api/merchants",
                body={"merchantId": merchant_id, "displayName": f"Eval {merchant_id}"},
            ),
            201,
        )
        self.key: str = created["apiKey"]["apiKey"]
        sim = f"/merchant-sim/v1/shops/{merchant_id}"
        endpoint = expect(
            self.call(
                "PUT", "/api/webhook-endpoint", body={"url": f"http://localhost:8080{sim}/webhooks"}
            ),
            201,
        )
        expect(
            call("PUT", f"{sim}/secret", role="anonymous", body={"secret": endpoint["secret"]}), 200
        )
        if shop_failure is not None:
            faults = {"failNext": 1000, "status": shop_failure}
            expect(call("POST", f"{sim}/faults", role="anonymous", body=faults), 200)

    def call(self, method: str, path: str, **kwargs: Any) -> Response:
        return call(method, path, key=self.key, **kwargs)

    def create(
        self, reference: str, amount: int, *, idempotency_key: str | None = None
    ) -> Response:
        return self.call(
            "POST",
            "/api/payment-intents",
            body={"merchantReference": reference, "amount": amount, "currency": "IDR"},
            headers={"Idempotency-Key": idempotency_key or f"key-{reference}"},
        )

    def paid(self, reference: str, amount: int) -> str:
        payment: str = expect(self.create(reference, amount), 201)["id"]
        expect(self.call("POST", f"/api/payment-intents/{payment}/start"), 200, 202)
        expect(
            call(
                "POST",
                f"/provider-sim/v1/payments/{payment}/pay",
                role="provider",
                body={"amount": amount, "currency": "IDR"},
            ),
            200,
        )
        wait_state(payment, "SUCCESS")
        return payment

    def refund(self, payment: str, amount: int, key: str) -> dict[str, Any]:
        body: dict[str, Any] = expect(
            self.call(
                "POST",
                f"/api/refunds/payment-intents/{payment}",
                body={"amount": amount, "reason": "Customer returned the goods"},
                headers={"Idempotency-Key": key},
            ),
            200,
            201,
        )
        return body

    def settle(self) -> str:
        batch: dict[str, Any] = expect(
            call("POST", "/api/settlements/batches", query={"merchantId": self.id}), 201
        )
        batch_id: str = batch["id"]

        def sent() -> bool:
            view = call("GET", f"/api/reconciliation/three-way/batches/{batch_id}").body
            return bool(view["payoutStatus"] != "SENT")

        wait_for(f"batch {batch_id} to leave SENT", sent)
        return batch_id


def value_date(batch_id: str) -> dt.date:
    view = call("GET", f"/api/reconciliation/three-way/batches/{batch_id}").body
    return dt.date.fromisoformat(view["provider"]["expectedValueDate"])


def settled_batches(merchants: list[Merchant], batch_ids: list[str]) -> list[dict[str, Any]]:
    """The settlement batches these merchants just paid out, as PayFlow records them."""
    rows: list[dict[str, Any]] = []
    for merchant in merchants:
        listed = expect(
            call("GET", "/api/settlements/batches", query={"merchantId": merchant.id}), 200
        )
        rows += [batch for batch in listed if batch["id"] in batch_ids]
    return rows


def utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def report_days(
    settled: list[dict[str, Any]], today: Callable[[], dt.date] = utc_today
) -> list[dt.date]:
    """The days the provider's settlement reports cover these payouts, one report per day.

    The simulator files a payout under the UTC date it made it, so the seeder's local date is the
    wrong day for hours on end east or west of UTC (00:00-07:00 in Jakarta).
    """
    days = set()
    for batch in settled:
        stamp = batch.get("inTransitAt") or batch.get("createdAt")
        if stamp:
            days.add(dt.datetime.fromisoformat(stamp).astimezone(dt.UTC).date())
    return sorted(days) or [today()]


def import_settlement_reports(merchants: list[Merchant], batch_ids: list[str]) -> None:
    """Fetch the provider's report for each day these batches were paid out, and import it."""
    for day in report_days(settled_batches(merchants, batch_ids)):
        report = expect(
            call(
                "GET",
                "/provider-sim/v1/reports/settlement",
                role="provider",
                query={"date": day.isoformat()},
            ),
            200,
        )
        expect(call("POST", "/api/reconciliation/reports", body=report), 200, 201)


def signed_provider_webhook(payment: str, status: str, amount: int) -> Response:
    transaction = case_file(payment)["providerTransactions"][0]["providerTransactionId"]
    body = json.dumps(
        {
            "providerEventId": f"evt-seed-{uuid.uuid4()}",
            "providerTransactionId": transaction,
            "paymentIntentId": payment,
            "status": status,
            "amount": amount,
            "currency": "IDR",
        }
    )
    stamp = str(int(time.time()))
    mac = hmac.new(WEBHOOK_SECRET.encode(), f"{stamp}.{body}".encode(), hashlib.sha256)
    signature = f"t={stamp},v1={mac.hexdigest()}"
    return call(
        "POST",
        "/fake-provider/webhook",
        role="anonymous",
        raw=body.encode(),
        headers={"X-Provider-Signature": signature},
    )


# The variants. Each returns its payment id; the merchant reference is SEED-<NAME>-1.


@dataclass
class Seeded:
    id: str
    category: str
    merchant_id: str
    merchant_reference: str
    payment_intent_id: str
    expect: Expect
    note: str


def seed(
    index: list[Seeded],
    name: str,
    category: str,
    merchant: Merchant,
    payment: str,
    expectation: Expect,
    note: str,
) -> None:
    index.append(
        Seeded(f"seed-{name}", category, merchant.id, reference(name), payment, expectation, note)
    )


def reference(name: str) -> str:
    return f"SEED-{name.upper()}-1"


WORLDS = {
    "dev": "PayFlow's dev-scenarios profile on an empty database: its seven scenarios, read only",
    "seeded": "PayFlow's default profile with PAYFLOW_WORKERS_ENABLED=false on an empty database",
}


def main() -> None:
    world = sys.argv[1] if len(sys.argv) > 1 else ""
    if world not in WORLDS:
        worlds = "; ".join(f"{name}: {needs}" for name, needs in WORLDS.items())
        raise SystemExit(f"usage: seed_payflow.py {{dev|seeded}} ({worlds})")
    seeded_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    expect(call("GET", "/actuator/health", role="anonymous"), 200)
    has_dev = bool(
        call(
            "GET",
            "/api/payment-intents",
            query={"merchantId": "scn-healthy", "merchantReference": "SCN-HEALTHY-1"},
        ).body
    )
    if world == "dev":
        # PayFlow's own seven, as its seeder left them: nothing here runs a worker.
        if not has_dev:
            raise SystemExit("the dev world is PayFlow started with the dev-scenarios profile")
        write("dev", seeded_at, dev_rows())
        return
    # The seeded world is separate: running the outbox here would send PayFlow's stuck
    # dev-scenario refund, and PayFlow's seeder would drain this world's unknown outcomes.
    if has_dev:
        raise SystemExit("the seeded world needs a database without PayFlow's dev scenarios")
    # One merchant per scenario, with fixed names so golden.yaml's lookups find them; a database
    # seeded before would already have them.
    if call("GET", "/api/merchants/seed-healthy-success").status == 200:
        raise SystemExit("this database was seeded already: start from an empty one")
    clear_provider_faults()
    expect(call("DELETE", "/bank-sim/v1/faults", role="bank"), 200, 204)
    cases: list[Seeded] = []

    # Healthy: nothing to do, whatever the payment went through.
    m = Merchant("seed-healthy-success")
    p = m.paid(reference("healthy-success"), 55000)
    seed(
        cases, "healthy-success", "healthy", m, p, HEALTHY, "captured, waiting for the next payout"
    )

    m = Merchant("seed-healthy-partial-refund")
    p = m.paid(reference("healthy-partial-refund"), 180000)
    refund = m.refund(p, 30000, "refund-partial-1")
    wait_for(
        "the partial refund",
        lambda: call("GET", f"/api/refunds/{refund['id']}").body["status"] == "COMPLETED",
    )
    seed(cases, "healthy-partial-refund", "healthy", m, p, HEALTHY, "a 30000 refund completed once")

    m = Merchant("seed-healthy-refunded")
    p = m.paid(reference("healthy-refunded"), 75000)
    refund = m.refund(p, 75000, "refund-full-1")
    wait_state(p, "REFUNDED")
    seed(cases, "healthy-refunded", "healthy", m, p, HEALTHY, "refunded in full, one provider call")

    # Duplicate retries with the same idempotency key: one payment, one refund.
    m = Merchant("seed-duplicate-create")
    name = "duplicate-create"
    first = expect(m.create(reference(name), 92000, idempotency_key="dup-create-1"), 201)
    expect(m.create(reference(name), 92000, idempotency_key="dup-create-1"), 200)
    p = first["id"]
    expect(m.call("POST", f"/api/payment-intents/{p}/start"), 200, 202)
    expect(
        call(
            "POST",
            f"/provider-sim/v1/payments/{p}/pay",
            role="provider",
            body={"amount": 92000, "currency": "IDR"},
        ),
        200,
    )
    wait_state(p, "SUCCESS")
    seed(cases, name, "duplicate_retry", m, p, HEALTHY, "creation sent twice with one key")

    m = Merchant("seed-duplicate-refund")
    name = "duplicate-refund"
    p = m.paid(reference(name), 64000)
    refund = m.refund(p, 20000, "dup-refund-1")
    m.refund(p, 20000, "dup-refund-1")
    wait_for(
        "the refund",
        lambda: call("GET", f"/api/refunds/{refund['id']}").body["status"] == "COMPLETED",
    )
    seed(cases, name, "duplicate_retry", m, p, HEALTHY, "a 20000 refund sent twice with one key")

    # The shop's endpoint fails every delivery; the payment itself is fine.
    for name, status, note in (
        ("webhook-500", 500, "the shop answers HTTP 500"),
        ("webhook-503", 503, "the shop answers HTTP 503"),
        ("webhook-redirect", 302, "the shop answers with a redirect, never followed"),
    ):
        m = Merchant(f"seed-{name}", shop_failure=status)
        p = m.paid(reference(name), 41000)

        def failed_twice(payment: str = p) -> bool:
            run_merchant_webhooks()
            events = call("GET", "/api/events", query={"paymentIntentId": payment}).body
            return bool(events) and all(event["attempts"] >= 2 for event in events)

        wait_for(f"{name} retries", failed_twice, 60)
        seed(cases, name, "webhook_failing", m, p, WEBHOOK, note)

    # Payouts and the bank: one clean, one held after payout, one dropped, one misreferenced.
    clean = Merchant("seed-healthy-reconciled")
    clean_payment = clean.paid(reference("healthy-reconciled"), 210000)
    quiet_outbox()
    batches = [clean.settle()]

    held = Merchant("seed-held-chargeback")
    held_payment = held.paid(reference("held-chargeback"), 88000)
    quiet_outbox()
    batches.append(held.settle())

    dropped = Merchant("seed-missing-credit")
    dropped_payment = dropped.paid(reference("missing-credit"), 133000)
    quiet_outbox()
    expect(
        call("POST", "/bank-sim/v1/faults", role="bank", body={"mode": "DROP_CREDIT", "times": 1}),
        200,
    )
    batches.append(dropped.settle())

    misrouted = Merchant("seed-wrong-reference")
    misrouted_payment = misrouted.paid(reference("wrong-reference"), 97000)
    quiet_outbox()
    expect(
        call(
            "POST", "/bank-sim/v1/faults", role="bank", body={"mode": "WRONG_REFERENCE", "times": 1}
        ),
        200,
    )
    batches.append(misrouted.settle())

    import_settlement_reports([clean, held, dropped, misrouted], batches)
    # Close the bank's days past the value-date window, so the dropped credit is declared missing.
    through = max(value_date(batch) for batch in batches) + dt.timedelta(days=3)
    expect(
        call(
            "POST",
            "/bank-sim/v1/days/close",
            role="bank",
            body={"currency": "IDR", "through": through.isoformat()},
        ),
        200,
    )
    expect(call("POST", "/api/bank/statements/pull"), 200)

    def reconciled() -> bool:
        expect(call("POST", "/api/reconciliation/three-way/run"), 200)
        return state(clean_payment) == "RECONCILED"

    wait_for("reconciliation", reconciled)
    seed(
        cases,
        "healthy-reconciled",
        "healthy",
        clean,
        clean_payment,
        HEALTHY,
        "paid out and matched by the bank",
    )
    seed(
        cases,
        "missing-credit",
        "statement_line_missing",
        dropped,
        dropped_payment,
        STATEMENT,
        "the bank dropped the payout credit: MISSING_CREDIT",
    )
    seed(
        cases,
        "wrong-reference",
        "statement_line_missing",
        misrouted,
        misrouted_payment,
        STATEMENT,
        "the bank booked the credit under a wrong reference: UNMATCHED_CREDIT",
    )

    # Held for a decision: the provider contradicts a capture, and reversing it is the safe answer.
    expect(
        call("POST", f"/provider-sim/v1/payments/{held_payment}/chargeback", role="provider"), 200
    )
    wait_state(held_payment, "MANUAL_REVIEW")
    seed(
        cases,
        "held-chargeback",
        "unknown_outcome_held",
        held,
        held_payment,
        REVERSAL,
        "a chargeback after payout holds the payment; the case allows REQUIRE_REVERSAL",
    )

    m = Merchant("seed-held-failed-after-success")
    name = "held-failed-after-success"
    p = m.paid(reference(name), 69000)
    expect(signed_provider_webhook(p, "FAILED", 69000), 202)
    wait_state(p, "MANUAL_REVIEW")
    seed(
        cases,
        name,
        "unknown_outcome_held",
        m,
        p,
        REVERSAL,
        "the provider sent FAILED after SUCCESS; held, the case allows REQUIRE_REVERSAL",
    )

    # Provider calls with no definite outcome, on payments that aren't held. Made after every
    # other step that runs the outbox, so nothing resolves them afterwards.
    m = Merchant("seed-unknown-needs-review")
    name = "unknown-needs-review"
    p = m.paid(reference(name), 150000)
    quiet_outbox()
    provider_fault("REFUND", "TIMEOUT_AFTER_COMMIT", 1000)
    provider_fault("LOOKUP", "UNAVAILABLE", 1000)
    m.refund(p, 50000, "refund-escalated-1")
    wait_for(
        "escalation",
        lambda: bool(outbox_calls(p)) and outbox_calls(p)[0]["status"] == "NEEDS_REVIEW",
        600,
    )
    seed(
        cases,
        name,
        "provider_outcome_unknown",
        m,
        p,
        UNKNOWN,
        "a refund with no outcome after 8 attempts:"
        " NEEDS_REVIEW and a PROVIDER_OUTCOME_UNKNOWN case",
    )

    m = Merchant("seed-unknown-pending")
    name = "unknown-pending"
    p = m.paid(reference(name), 125000)
    m.refund(p, 40000, "refund-unknown-1")
    wait_for(
        "an unknown outcome",
        lambda: bool(outbox_calls(p)) and outbox_calls(p)[0]["attempts"] >= 2,
        60,
    )
    seed(
        cases,
        name,
        "provider_outcome_unknown",
        m,
        p,
        UNKNOWN,
        "a refund PENDING with a lastError, retried under the same key",
    )

    m = Merchant("seed-unknown-reversal")
    name = "unknown-reversal"
    p = m.paid(reference(name), 83000)
    provider_fault("REVERSAL", "TIMEOUT_AFTER_COMMIT", 1000)
    expect(call("POST", f"/provider-sim/v1/payments/{p}/chargeback", role="provider"), 200)
    wait_for(
        "an unknown reversal",
        lambda: bool(outbox_calls(p)) and outbox_calls(p)[0]["attempts"] >= 2,
        60,
    )
    seed(
        cases,
        name,
        "provider_outcome_unknown",
        m,
        p,
        UNKNOWN,
        "the provider asked for the money back before payout; the reversal call has no outcome",
    )
    clear_provider_faults()

    run_merchant_webhooks()

    write("seeded", seeded_at, seeded_rows(cases))


def dev_rows() -> list[dict[str, Any]]:
    rows = []
    for case_id, merchant_id, merchant_reference, expectation in DEV_SCENARIOS:
        found = call(
            "GET",
            "/api/payment-intents",
            query={"merchantId": merchant_id, "merchantReference": merchant_reference},
        ).body
        rows.append(
            row(
                case_id,
                "payflow-dev-scenarios",
                case_id.removeprefix("dev-").replace("-", "_"),
                merchant_id,
                merchant_reference,
                found[0]["id"],
                expectation,
                "seeded by PayFlow's dev-scenarios profile",
            )
        )
    return rows


def seeded_rows(cases: list[Seeded]) -> list[dict[str, Any]]:
    return [
        row(
            case.id,
            "seeder",
            case.category,
            case.merchant_id,
            case.merchant_reference,
            case.payment_intent_id,
            case.expect,
            case.note,
        )
        for case in cases
    ]


def write(world: str, seeded_at: str, rows: list[dict[str, Any]]) -> None:
    """Replace this world's rows in scenarios.json, keeping the other world's."""
    document: dict[str, Any] = (
        json.loads(OUT.read_text()) if OUT.exists() else {"worlds": {}, "scenarios": []}
    )
    document["payflow_commit"] = ENV.get("PAYFLOW_COMMIT", "unknown")
    document["worlds"][world] = {"seeded_at": seeded_at, "payflow": WORLDS[world]}
    kept = [entry for entry in document["scenarios"] if entry["world"] != world]
    for entry in rows:
        entry["world"] = world
    document["scenarios"] = sorted(
        kept + rows, key=lambda entry: (entry["world"] != "dev", entry["id"])
    )
    OUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUT}: {len(rows)} {world} scenarios, {len(document['scenarios'])} in all")


def row(
    case_id: str,
    source: str,
    category: str,
    merchant_id: str,
    merchant_reference: str,
    payment: str,
    expectation: Expect,
    note: str,
) -> dict[str, Any]:
    payload = case_file(payment)
    return {
        "id": case_id,
        "source": source,
        "category": category,
        "lookup": {"merchant_id": merchant_id, "merchant_reference": merchant_reference},
        "payment_intent_id": payment,
        "state": payload["payment"]["state"],
        "expect": {"classification": expectation.classification, "proposal": expectation.proposal},
        "note": note,
    }


if __name__ == "__main__":
    main()
