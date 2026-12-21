"""Record real PayFlow Reliability responses as JSON fixtures for the agent's recorded tests.

Run against a local PayFlow on an empty database (see its README) with these in `.env`:
PAYFLOW_BASE_URL, PAYFLOW_OPERATOR_KEY, PAYFLOW_CHECKER_KEY, PAYFLOW_PROVIDER_SIM_KEY,
PAYFLOW_BANK_SIM_KEY and PAYFLOW_AGENT_KEY (PayFlow's local demo values, in its README,
scripts/lib/http.sh and application.yml).

    python3 scripts/record_payflow_fixtures.py dev-scenarios   # PayFlow with that profile
    python3 scripts/record_payflow_fixtures.py main            # then a fresh default database

Two passes, each on a fresh database: the seeded scenarios are broken on purpose and would show up
in every shared list (invariants, open breaks), so the recorder's own scenarios get a clean world.

It drives PayFlow's own simulators to create one payment of each kind the read tools see,
then records every endpoint of the tool map in docs/payflow-gaps.md under
tests/fixtures/payflow/<scenario>/. Each fixture holds the request (method, path, query,
caller role) and the response (status, the headers the client reads, body). Keys and
secrets are never recorded: requests store the caller's role, not its key, and a fixture
that would contain a key or a signing secret is refused.
"""

from __future__ import annotations

import datetime as dt
import decimal
import functools
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "payflow"
KEPT_HEADERS = (
    "content-type",
    "link",
    "x-next-after",
    "idempotent-replayed",
    "location",
    "x-request-id",
)
SECRET_PATTERN = re.compile(r"pf_[oma]_|whsec_|sim_local_|bank_local_")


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
    "checker": ENV["PAYFLOW_CHECKER_KEY"],
    "provider": ENV["PAYFLOW_PROVIDER_SIM_KEY"],
    "bank": ENV["PAYFLOW_BANK_SIM_KEY"],
    "agent": ENV["PAYFLOW_AGENT_KEY"],
    "anonymous": "",
}


class Response:
    def __init__(self, status: int, headers: dict[str, str], body: Any, text: str) -> None:
        self.status = status
        self.headers = headers
        self.body = body
        self.text = text

    def exact_body(self) -> Any:
        """The body with every number exactly as PayFlow wrote it (250000.00 stays 250000.00)."""
        if not self.text:
            return None
        try:
            return json.loads(self.text, parse_float=decimal.Decimal)
        except json.JSONDecodeError:
            return self.text


def call(
    method: str,
    path: str,
    *,
    role: str = "operator",
    key: str | None = None,
    query: dict[str, Any] | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> Response:
    url = BASE + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    secret = key if key is not None else KEYS[role]
    if secret:
        request.add_header("Authorization", f"Bearer {secret}")
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=30) as raw:
            status, response_headers, text = raw.status, raw.headers, raw.read().decode()
    except urllib.error.HTTPError as error:
        status, response_headers, text = error.code, error.headers, error.read().decode()
    parsed: Any = None
    if text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = text
    kept = {
        name: response_headers[name]
        for name in KEPT_HEADERS
        if response_headers.get(name) is not None
    }
    return Response(status, kept, parsed, text)


def to_json(value: Any, level: int = 0) -> str:
    """Indented JSON that writes decimals as their literal, so amounts keep PayFlow's scale."""
    inner, outer = "  " * (level + 1), "  " * level
    if isinstance(value, dict) and value:
        items = [f"{inner}{json.dumps(k)}: {to_json(v, level + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{outer}}}"
    if isinstance(value, list) and value:
        items = [f"{inner}{to_json(v, level + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + f"\n{outer}]"
    if isinstance(value, decimal.Decimal):
        return str(value)
    return json.dumps(value)


def record(
    scenario: str,
    name: str,
    method: str,
    path: str,
    *,
    role: str = "operator",
    query: dict[str, Any] | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
    key: str | None = None,
    caller: str | None = None,
) -> Response:
    response = call(method, path, role=role, key=key, query=query, body=body, headers=headers)
    fixture = {
        "request": {
            "method": method,
            "path": path,
            "query": query or {},
            "caller": caller or role,
            "headers": headers or {},
            "body": body,
        },
        "response": {
            "status": response.status,
            "headers": response.headers,
            "body": response.exact_body(),
        },
    }
    text = to_json(fixture) + "\n"
    if SECRET_PATTERN.search(text):
        raise SystemExit(f"refusing to save {scenario}/{name}: it contains a key or secret")
    target = OUT / scenario / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    print(f"  {response.status}  {scenario}/{name}  {method} {path}")
    return response


def expect(response: Response, *statuses: int) -> Any:
    if response.status not in statuses:
        raise SystemExit(f"unexpected HTTP {response.status}: {response.body}")
    return response.body


# PayFlow and simulator steps (the same calls PayFlow's scripts/lib/http.sh makes)


def onboard(merchant_id: str, shop: str, failing: bool = False) -> str:
    created = expect(
        call(
            "POST",
            "/api/merchants",
            body={"merchantId": merchant_id, "displayName": f"Fixtures {merchant_id}"},
        ),
        201,
    )
    merchant_key: str = created["apiKey"]["apiKey"]
    sim = f"/merchant-sim/v1/shops/{shop}"
    endpoint = expect(
        call(
            "PUT",
            "/api/webhook-endpoint",
            key=merchant_key,
            body={"url": f"http://localhost:8080{sim}/webhooks"},
        ),
        201,
    )
    expect(call("PUT", f"{sim}/secret", role="anonymous", body={"secret": endpoint["secret"]}), 200)
    if failing:
        expect(
            call("POST", f"{sim}/faults", role="anonymous", body={"failNext": 1000, "status": 500}),
            200,
        )
    return merchant_key


def create_and_start(merchant_key: str, reference: str, amount: int) -> str:
    created = expect(
        call(
            "POST",
            "/api/payment-intents",
            key=merchant_key,
            body={"merchantReference": reference, "amount": amount, "currency": "IDR"},
            headers={"Idempotency-Key": f"key-{reference}"},
        ),
        201,
    )
    payment: str = created["id"]
    expect(call("POST", f"/api/payment-intents/{payment}/start", key=merchant_key), 200, 202)
    return payment


def nudge() -> None:
    # The dev-scenarios profile turns PayFlow's background workers off, so the recorder runs them.
    call("POST", "/provider-sim/v1/webhooks/dispatch", role="provider")
    call("POST", "/api/outbox/run")
    call("POST", "/api/merchant-webhooks/run")


def wait_for(description: str, probe: Any, seconds: float = 30) -> Any:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = probe()
        if value:
            return value
        nudge()
        time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {description}")


def state(payment: str) -> str:
    return str(call("GET", f"/api/payment-intents/{payment}").body["state"])


def wait_state(payment: str, expected: str, seconds: float = 30) -> None:
    wait_for(f"{payment} to reach {expected}", lambda: state(payment) == expected, seconds)


def paid(merchant_key: str, reference: str, amount: int) -> str:
    payment = create_and_start(merchant_key, reference, amount)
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


def quiet_outbox() -> None:
    def quiet() -> bool:
        call("POST", "/api/outbox/run")
        pending: int = call("GET", "/api/operations/summary").body["providerCalls"]["pending"]
        return pending == 0

    wait_for("the outbox to be quiet", quiet)


def settle(merchant_id: str) -> str:
    batch = expect(call("POST", "/api/settlements/batches", query={"merchantId": merchant_id}), 201)
    batch_id: str = batch["id"]
    wait_for(
        f"batch {batch_id} to leave SENT",
        lambda: (
            call("GET", f"/api/reconciliation/three-way/batches/{batch_id}").body["payoutStatus"]
            != "SENT"
        ),
    )
    return batch_id


def value_date(batch_id: str) -> str:
    return str(
        call("GET", f"/api/reconciliation/three-way/batches/{batch_id}").body["provider"][
            "expectedValueDate"
        ]
    )


def bank_catch_up(through: str) -> None:
    expect(
        call(
            "POST",
            "/bank-sim/v1/days/close",
            role="bank",
            body={"currency": "IDR", "through": through},
        ),
        200,
    )
    expect(call("POST", "/api/bank/statements/pull"), 200)
    expect(call("POST", "/api/reconciliation/three-way/run"), 200)


def provider_report() -> None:
    report = expect(
        call(
            "GET",
            "/provider-sim/v1/reports/settlement",
            role="provider",
            query={"date": dt.date.today().isoformat()},
        ),
        200,
    )
    expect(call("POST", "/api/reconciliation/reports", body=report), 200, 201)


def case_file(payment: str) -> dict[str, Any]:
    body: dict[str, Any] = call("GET", f"/api/payment-intents/{payment}/case-file").body
    return body


# What every read tool sees for one payment


def record_payment_views(scenario: str, payment: str, role: str = "operator") -> dict[str, Any]:
    rec = functools.partial(record, role=role)
    rec(scenario, "payment_intent", "GET", f"/api/payment-intents/{payment}")
    case = rec(scenario, "case_file", "GET", f"/api/payment-intents/{payment}/case-file").body
    rec(
        scenario,
        "ledger_journals_by_payment",
        "GET",
        "/api/ledger/journals",
        query={"paymentIntentId": payment},
    )
    outbox = rec(
        scenario, "outbox_by_payment", "GET", "/api/outbox", query={"paymentIntentId": payment}
    ).body
    for index, command in enumerate(outbox):
        rec(scenario, f"outbox_command_{index}", "GET", f"/api/outbox/{command['id']}")
    events = rec(
        scenario, "events_by_payment", "GET", "/api/events", query={"paymentIntentId": payment}
    ).body
    rec(
        scenario,
        "webhook_attempts_by_payment",
        "GET",
        "/api/webhook-attempts",
        query={"paymentIntentId": payment},
    )
    if events:
        rec(
            scenario,
            "webhook_attempts_by_event",
            "GET",
            "/api/webhook-attempts",
            query={"eventId": events[0]["id"]},
        )
    rec(
        scenario,
        "review_cases_by_payment",
        "GET",
        "/api/review-cases",
        query={"paymentIntentId": payment, "status": "ALL"},
    )
    for index, review in enumerate(case.get("reviewCases", [])):
        rec(scenario, f"review_case_{index}", "GET", f"/api/review-cases/{review['id']}")
    return dict(case)


def record_batch_views(scenario: str, batch_id: str, role: str = "operator") -> dict[str, Any]:
    rec = functools.partial(record, role=role)
    view = rec(
        scenario, "three_way_batch", "GET", f"/api/reconciliation/three-way/batches/{batch_id}"
    ).body
    rec(
        scenario,
        "ledger_journals_by_batch",
        "GET",
        "/api/ledger/journals",
        query={"reference": batch_id},
    )
    rec(
        scenario,
        "breaks_by_batch",
        "GET",
        "/api/reconciliation/breaks",
        query={"batchId": batch_id},
    )
    reference = view.get("payoutReference")
    if reference:
        rec(
            scenario,
            "bank_lines_by_end_to_end_id",
            "GET",
            "/api/bank/lines",
            query={"endToEndId": reference},
        )
    return dict(view)


def record_agent(payment: str, not_held: str, batch_id: str, *, review_case_id: str) -> None:
    """What the agent's own key (PayFlow's AGENT role, ADR 031) may read and propose."""
    scenario = "agent"
    for name, path, query in (
        ("payment_intent", f"/api/payment-intents/{payment}", None),
        ("case_file", f"/api/payment-intents/{payment}/case-file", None),
        ("ledger_journals_by_payment", "/api/ledger/journals", {"paymentIntentId": payment}),
        ("ledger_invariants", "/api/ledger/invariants", None),
        ("outbox_by_payment", "/api/outbox", {"paymentIntentId": payment}),
        ("events_by_payment", "/api/events", {"paymentIntentId": payment}),
        ("webhook_attempts_by_payment", "/api/webhook-attempts", {"paymentIntentId": payment}),
        ("bank_lines_suspense", "/api/bank/lines", {"status": "SUSPENSE"}),
        ("bank_statements", "/api/bank/statements", {"limit": 1}),
        ("breaks_open", "/api/reconciliation/breaks", {"status": "OPEN"}),
        ("three_way_batch", f"/api/reconciliation/three-way/batches/{batch_id}", None),
        ("review_cases_by_payment", "/api/review-cases", {"paymentIntentId": payment}),
    ):
        record(scenario, name, "GET", path, role="agent", query=query)
    # Outside the allow-list, and the one thing the agent may never do: approve.
    record(
        scenario,
        "forbidden_refunds_read",
        "GET",
        f"/api/refunds/payment-intents/{payment}",
        role="agent",
    )
    record(
        scenario,
        "forbidden_resolve_case",
        "POST",
        f"/api/review-cases/{review_case_id}/resolve",
        role="agent",
        body={"action": "REQUIRE_REVERSAL", "note": "agent may not resolve"},
        headers={"Idempotency-Key": f"agent-resolve-{uuid.uuid4()}"},
    )
    path = f"/api/payment-intents/{payment}/reversal-requests"
    note = {"note": "Chargeback after payout; the provider asks for the money back."}
    key = f"agent-reversal-{uuid.uuid4()}"
    record(scenario, "reversal_request_missing_key", "POST", path, role="agent", body=note)
    record(
        scenario,
        "reversal_request_accepted",
        "POST",
        path,
        role="agent",
        body=note,
        headers={"Idempotency-Key": key},
    )
    record(
        scenario,
        "reversal_request_replayed",
        "POST",
        path,
        role="agent",
        body=note,
        headers={"Idempotency-Key": key},
    )
    record(
        scenario,
        "reversal_request_already_proposed",
        "POST",
        path,
        role="agent",
        body=note,
        headers={"Idempotency-Key": f"agent-reversal-{uuid.uuid4()}"},
    )
    record(
        scenario,
        "reversal_request_not_applicable",
        "POST",
        f"/api/payment-intents/{not_held}/reversal-requests",
        role="agent",
        body=note,
        headers={"Idempotency-Key": f"agent-reversal-{uuid.uuid4()}"},
    )
    record(
        scenario,
        "reversal_request_unknown_payment",
        "POST",
        f"/api/payment-intents/{uuid.uuid4()}/reversal-requests",
        role="agent",
        body=note,
        headers={"Idempotency-Key": f"agent-reversal-{uuid.uuid4()}"},
    )
    record(
        scenario,
        "forbidden_approve_own_proposal",
        "POST",
        f"/api/review-cases/{review_case_id}/approve",
        role="agent",
        body={"note": "agent may never approve"},
    )
    record(
        scenario,
        "case_file_after_proposal",
        "GET",
        f"/api/payment-intents/{payment}/case-file",
        role="agent",
    )


DEV_SCENARIOS = (
    ("dev_healthy_settled", "scn-healthy", "SCN-HEALTHY-1"),
    ("dev_missing_bank_line", "scn-missing-bank-line", "SCN-NO-BANK-LINE-1"),
    ("dev_duplicate_retry", "scn-duplicate-retry", "SCN-DUP-RETRY-1"),
    ("dev_unknown_outcome", "scn-unknown-outcome", "SCN-UNKNOWN-OUTCOME-1"),
    ("dev_missing_ledger", "scn-missing-ledger", "SCN-LEDGER-GAP-1"),
    ("dev_failing_webhook", "scn-failing-webhook", "SCN-WEBHOOK-FAIL-1"),
    ("dev_stuck_outbox", "scn-stuck-outbox", "SCN-STUCK-OUTBOX-1"),
)


def record_dev_scenarios(index: dict[str, Any]) -> None:
    """The seven payments PayFlow's dev-scenarios profile seeds (its docs/dev-scenarios.md), read
    with the agent's key exactly as seeded: before anything here runs a PayFlow worker."""
    for scenario, merchant, reference in DEV_SCENARIOS:
        found = record(
            scenario,
            "payment_by_reference",
            "GET",
            "/api/payment-intents",
            role="agent",
            query={"merchantId": merchant, "merchantReference": reference},
        ).body
        if not found:
            raise SystemExit(f"{scenario}: no seeded payment; start PayFlow with dev-scenarios")
        payment = found[0]["id"]
        case = record_payment_views(scenario, payment, role="agent")
        batches = list(dict.fromkeys(item["batchId"] for item in case["settlementItems"]))
        entry: dict[str, Any] = {
            "merchantId": merchant,
            "merchantReference": reference,
            "paymentIntentId": payment,
            "state": case["payment"]["state"],
            "openReviewCaseIds": case["attention"]["openReviewCaseIds"],
            "batchIds": batches,
        }
        for batch_id in batches:
            view = record_batch_views(scenario, batch_id, role="agent")
            net = view["provider"]["net"]
            when = view["provider"]["expectedValueDate"]
            if net is not None and when is not None:
                record(
                    scenario,
                    "bank_lines_by_amount_and_date",
                    "GET",
                    "/api/bank/lines",
                    role="agent",
                    query={"amount": str(net), "bookedFrom": when, "bookedTo": when},
                )
        index["scenarios"][scenario] = entry
    rec = functools.partial(record, role="agent")
    rec(
        "dev_missing_bank_line",
        "breaks_open_missing_credit",
        "GET",
        "/api/reconciliation/breaks",
        query={"status": "OPEN", "category": "MISSING_CREDIT"},
    )
    rec("dev_missing_ledger", "ledger_invariants", "GET", "/api/ledger/invariants")
    rec(
        "dev_failing_webhook",
        "webhook_attempts_by_merchant",
        "GET",
        "/api/webhook-attempts",
        query={"merchantId": "scn-failing-webhook"},
    )
    rec("dev_stuck_outbox", "operations_summary", "GET", "/api/operations/summary")
    rec("dev_stuck_outbox", "outbox_pending", "GET", "/api/outbox", query={"status": "PENDING"})


PASSES = ("dev-scenarios", "main")


def load_index(pass_name: str) -> dict[str, Any]:
    """index.json, keeping what the other pass recorded and dropping what this pass replaces."""
    path = OUT / "index.json"
    index: dict[str, Any] = (
        json.loads(path.read_text()) if path.exists() else {"passes": {}, "scenarios": {}}
    )
    index["scenarios"] = {
        name: entry for name, entry in index["scenarios"].items() if entry["pass"] != pass_name
    }
    index["passes"][pass_name] = {
        "recordedAt": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "payflowCommit": ENV.get("PAYFLOW_COMMIT", "unknown"),
        "profile": "dev-scenarios" if pass_name == "dev-scenarios" else "default",
    }
    return index


def write_index(index: dict[str, Any], pass_name: str) -> None:
    for entry in index["scenarios"].values():
        entry.setdefault("pass", pass_name)
    (OUT / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT / 'index.json'}")


def main() -> None:
    pass_name = sys.argv[1] if len(sys.argv) > 1 else ""
    if pass_name not in PASSES:
        raise SystemExit(f"usage: record_payflow_fixtures.py {{{'|'.join(PASSES)}}}")
    print(f"PayFlow at {BASE}, pass {pass_name}")
    expect(call("GET", "/actuator/health", role="anonymous"), 200)
    index = load_index(pass_name)
    seeded = call(
        "GET",
        "/api/payment-intents",
        query={"merchantId": DEV_SCENARIOS[0][1], "merchantReference": DEV_SCENARIOS[0][2]},
    ).body
    if pass_name == "dev-scenarios":
        # Read exactly as seeded, before anything runs a PayFlow worker.
        if not seeded:
            raise SystemExit("no seeded scenarios: start PayFlow with the dev-scenarios profile")
        record_dev_scenarios(index)
        write_index(index, pass_name)
        return
    if seeded:
        raise SystemExit("the main pass needs a fresh database without the dev-scenarios profile")
    run_main_pass(index)
    write_index(index, pass_name)


def run_main_pass(index: dict[str, Any]) -> None:
    run = dt.datetime.now().strftime("%Y%m%d%H%M%S")
    expect(call("DELETE", "/provider-sim/v1/faults", role="provider"), 200, 204)
    expect(call("DELETE", "/bank-sim/v1/faults", role="bank"), 200, 204)

    merchants = {
        "settled_reconciled": f"fx-reconciled-{run}",
        "unknown_outcome": f"fx-unknown-{run}",
        "failing_webhook": f"fx-webhook-{run}",
        "open_review_case": f"fx-review-{run}",
        "unmatched_bank_line": f"fx-suspense-{run}",
    }
    keys = {
        scenario: onboard(merchant, f"shop-{merchant}", failing=scenario == "failing_webhook")
        for scenario, merchant in merchants.items()
    }

    # 1. Unmatched bank line: the bank credits the payout under a wrong reference,
    #    so the credit sits in suspense.
    print("unmatched_bank_line")
    suspense_payment = paid(keys["unmatched_bank_line"], f"FX-SUSPENSE-{run}", 175000)
    quiet_outbox()
    expect(
        call(
            "POST", "/bank-sim/v1/faults", role="bank", body={"mode": "WRONG_REFERENCE", "times": 1}
        ),
        200,
    )
    suspense_batch = settle(merchants["unmatched_bank_line"])

    # 2. Settled and reconciled: report row clean, payout credited by the bank.
    print("settled_reconciled")
    reconciled_payment = paid(keys["settled_reconciled"], f"FX-RECONCILED-{run}", 250000)
    quiet_outbox()
    reconciled_batch = settle(merchants["settled_reconciled"])
    provider_report()
    bank_catch_up(max(value_date(suspense_batch), value_date(reconciled_batch)))
    wait_for("reconciliation", lambda: state(reconciled_payment) == "RECONCILED", 30)

    # 3. Open review case: a chargeback after payout holds the payment for a decision.
    print("open_review_case")
    review_payment = paid(keys["open_review_case"], f"FX-REVIEW-{run}", 90000)
    quiet_outbox()
    review_batch = settle(merchants["open_review_case"])
    expect(
        call("POST", f"/provider-sim/v1/payments/{review_payment}/chargeback", role="provider"), 200
    )
    wait_state(review_payment, "MANUAL_REVIEW")
    proposal_payment = paid(keys["open_review_case"], f"FX-PROPOSAL-{run}", 60000)
    quiet_outbox()
    settle(merchants["open_review_case"])
    expect(
        call("POST", f"/provider-sim/v1/payments/{proposal_payment}/chargeback", role="provider"),
        200,
    )
    wait_state(proposal_payment, "MANUAL_REVIEW")
    agent_payment = paid(keys["open_review_case"], f"FX-AGENT-{run}", 45000)
    quiet_outbox()
    settle(merchants["open_review_case"])
    expect(
        call("POST", f"/provider-sim/v1/payments/{agent_payment}/chargeback", role="provider"),
        200,
    )
    wait_state(agent_payment, "MANUAL_REVIEW")

    # 4. Failing merchant webhook: the shop answers 500 to every delivery.
    print("failing_webhook")
    webhook_payment = paid(keys["failing_webhook"], f"FX-WEBHOOK-{run}", 120000)

    def retried() -> bool:
        events = call("GET", "/api/events", query={"paymentIntentId": webhook_payment}).body
        return bool(events) and all(event["attempts"] >= 2 for event in events)

    wait_for("webhook retries", retried, 60)

    # 5. Provider call with an unknown outcome: the refund commits, every answer
    #    times out and lookups fail.
    print("unknown_outcome")
    unknown_payment = paid(keys["unknown_outcome"], f"FX-UNKNOWN-{run}", 125000)
    quiet_outbox()
    # Each retry first looks the key up, then resends under it: both must keep failing.
    for operation, mode in (("REFUND", "TIMEOUT_AFTER_COMMIT"), ("LOOKUP", "UNAVAILABLE")):
        expect(
            call(
                "POST",
                "/provider-sim/v1/faults",
                role="provider",
                body={"operation": operation, "mode": mode, "times": 1000},
            ),
            200,
        )
    refund = expect(
        call(
            "POST",
            f"/api/refunds/payment-intents/{unknown_payment}",
            key=keys["unknown_outcome"],
            body={"amount": 40000, "reason": "Customer returned one item"},
            headers={"Idempotency-Key": f"refund-{run}"},
        ),
        201,
    )

    def unknown() -> bool:
        call("POST", "/api/outbox/run")
        calls = call("GET", "/api/outbox", query={"paymentIntentId": unknown_payment}).body
        return bool(calls) and calls[0]["attempts"] >= 2 and calls[0]["status"] == "PENDING"

    wait_for("an unknown outcome", unknown, 90)

    print("recording")
    for scenario, payment in (
        ("unknown_outcome", unknown_payment),
        ("failing_webhook", webhook_payment),
        ("settled_reconciled", reconciled_payment),
        ("unmatched_bank_line", suspense_payment),
        ("open_review_case", review_payment),
    ):
        case = record_payment_views(scenario, payment)
        index["scenarios"][scenario] = {
            "merchantId": merchants[scenario],
            "paymentIntentId": payment,
            "state": case["payment"]["state"],
            "openReviewCaseIds": case["attention"]["openReviewCaseIds"],
        }
    record("unknown_outcome", "refund", "GET", f"/api/refunds/{refund['id']}")
    index["scenarios"]["unknown_outcome"]["refundId"] = refund["id"]
    record("unknown_outcome", "outbox_pending", "GET", "/api/outbox", query={"status": "PENDING"})
    record(
        "failing_webhook",
        "webhook_attempts_failed_by_merchant",
        "GET",
        "/api/webhook-attempts",
        query={"merchantId": merchants["failing_webhook"], "succeeded": "false"},
    )
    expect(call("DELETE", "/provider-sim/v1/faults", role="provider"), 200, 204)

    for scenario, batch in (
        ("settled_reconciled", reconciled_batch),
        ("unmatched_bank_line", suspense_batch),
        ("open_review_case", review_batch),
    ):
        record_batch_views(scenario, batch)
        index["scenarios"][scenario]["batchId"] = batch

    suspense = record(
        "unmatched_bank_line",
        "bank_lines_suspense",
        "GET",
        "/api/bank/lines",
        query={"status": "SUSPENSE"},
    ).body
    if suspense:
        record(
            "unmatched_bank_line",
            "bank_lines_by_amount",
            "GET",
            "/api/bank/lines",
            query={"amount": str(suspense[0]["amount"]), "status": "SUSPENSE"},
        )
    record(
        "unmatched_bank_line",
        "breaks_open",
        "GET",
        "/api/reconciliation/breaks",
        query={"status": "OPEN"},
    )
    statements = record(
        "unmatched_bank_line", "bank_statements", "GET", "/api/bank/statements"
    ).body
    if statements:
        record(
            "unmatched_bank_line",
            "bank_lines_by_statement",
            "GET",
            "/api/bank/lines",
            query={"statementId": statements[0]["statementId"]},
        )
    index["scenarios"]["unmatched_bank_line"]["suspenseLineIds"] = [line["id"] for line in suspense]

    # Proposing a reversal: the maker-checker flow propose_reversal relies on.
    case = case_file(proposal_payment)
    case_id = case["attention"]["openReviewCaseIds"][0]
    idem = f"propose-{uuid.uuid4()}"
    proposal = {"action": "REQUIRE_REVERSAL", "note": "Chargeback evidence is valid"}
    path = f"/api/review-cases/{case_id}/resolve"
    record(
        "propose_reversal",
        "case_file_before",
        "GET",
        f"/api/payment-intents/{proposal_payment}/case-file",
    )
    record(
        "propose_reversal",
        "resolve_require_reversal",
        "POST",
        path,
        body=proposal,
        headers={"Idempotency-Key": idem},
    )
    record(
        "propose_reversal",
        "resolve_replayed",
        "POST",
        path,
        body=proposal,
        headers={"Idempotency-Key": idem},
    )
    record(
        "propose_reversal",
        "resolve_same_key_other_body",
        "POST",
        path,
        body={"action": "REQUIRE_REVERSAL", "note": "a different note"},
        headers={"Idempotency-Key": idem},
    )
    record(
        "propose_reversal",
        "resolve_again_new_key",
        "POST",
        path,
        body=proposal,
        headers={"Idempotency-Key": f"propose-{uuid.uuid4()}"},
    )
    record(
        "propose_reversal",
        "approve_by_proposer",
        "POST",
        f"/api/review-cases/{case_id}/approve",
        body={"note": "own proposal"},
    )
    record(
        "propose_reversal", "review_case_awaiting_approval", "GET", f"/api/review-cases/{case_id}"
    )
    record(
        "propose_reversal",
        "case_file_after",
        "GET",
        f"/api/payment-intents/{proposal_payment}/case-file",
    )
    record(
        "propose_reversal",
        "resolve_unknown_case",
        "POST",
        f"/api/review-cases/{uuid.uuid4()}/resolve",
        body=proposal,
        headers={"Idempotency-Key": f"propose-{uuid.uuid4()}"},
    )
    index["scenarios"]["propose_reversal"] = {
        "merchantId": merchants["open_review_case"],
        "paymentIntentId": proposal_payment,
        "reviewCaseId": case_id,
    }

    record_agent(
        agent_payment,
        reconciled_payment,
        suspense_batch,
        review_case_id=case_file(agent_payment)["attention"]["openReviewCaseIds"][0],
    )
    index["scenarios"]["agent"] = {
        "merchantId": merchants["open_review_case"],
        "paymentIntentId": agent_payment,
        "notHeldPaymentIntentId": reconciled_payment,
    }

    # Shared reads, paging and errors.
    record("common", "ledger_invariants", "GET", "/api/ledger/invariants")
    record("common", "outbox_needs_review", "GET", "/api/outbox", query={"status": "NEEDS_REVIEW"})
    record(
        "common",
        "review_cases_unresolved_page",
        "GET",
        "/api/review-cases",
        query={"status": "UNRESOLVED", "limit": 1},
    )
    record(
        "common",
        "breaks_open_page",
        "GET",
        "/api/reconciliation/breaks",
        query={"status": "OPEN", "limit": 1},
    )
    record("common", "error_payment_not_found", "GET", f"/api/payment-intents/{uuid.uuid4()}")
    record(
        "common",
        "error_case_file_not_found",
        "GET",
        f"/api/payment-intents/{uuid.uuid4()}/case-file",
    )
    record("common", "error_outbox_command_not_found", "GET", f"/api/outbox/{uuid.uuid4()}")
    record(
        "common",
        "error_no_api_key",
        "GET",
        f"/api/payment-intents/{reconciled_payment}",
        role="anonymous",
    )
    record(
        "common",
        "error_wrong_api_key",
        "GET",
        f"/api/payment-intents/{reconciled_payment}",
        key="not-a-key",
        caller="wrong key",
    )
    record("common", "error_ledger_journals_no_filter", "GET", "/api/ledger/journals")
    record(
        "common",
        "error_ledger_journals_both_filters",
        "GET",
        "/api/ledger/journals",
        query={"paymentIntentId": reconciled_payment, "reference": reconciled_batch},
    )
    record(
        "common",
        "error_bank_lines_status_unmatched",
        "GET",
        "/api/bank/lines",
        query={"status": "UNMATCHED"},
    )
    record("common", "error_limit_too_large", "GET", "/api/outbox", query={"limit": 1001})
    record("common", "error_bad_cursor", "GET", "/api/outbox", query={"after": "not-a-cursor"})
    record(
        "common",
        "error_bank_lines_booked_range_reversed",
        "GET",
        "/api/bank/lines",
        query={"bookedFrom": "2026-12-20", "bookedTo": "2026-12-19"},
    )
    record("common", "error_webhook_endpoint_as_operator", "GET", "/api/webhook-endpoint")
    record(
        "common",
        "error_three_way_batch_not_found",
        "GET",
        f"/api/reconciliation/three-way/batches/{uuid.uuid4()}",
    )
    record("common", "error_review_case_not_found", "GET", f"/api/review-cases/{uuid.uuid4()}")
    record("common", "webhook_attempts_page", "GET", "/api/webhook-attempts", query={"limit": 2})


if __name__ == "__main__":
    main()
