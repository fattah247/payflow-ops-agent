# Recorded PayFlow responses

Real responses from a local PayFlow Reliability, for the read tools' recorded tests. Nothing here
is hand-written: `scripts/record_payflow_fixtures.py` produced every file in one run.

- **PayFlow commit:** `9213724` (branch `dev-feature/2026/reliability-hardening`), built from a
  clean export of that commit with `docker compose up -d --build`, on an empty database.
- **Recorded:** 2026-12-18 09:08 UTC (`index.json` has the exact time and every id).
- **Caller:** the operator key (`ops-ana`) unless a fixture's `request.caller` says otherwise;
  everything under `agent/` uses the agent's own key (PayFlow's `AGENT` role, `agent:ops-agent`).
  Fixtures never hold a key or a signing secret; the recorder refuses to save one that would.

## Layout

One file per call: `<scenario>/<name>.json`.

```json
{
  "request":  {"method": "GET", "path": "/api/...", "query": {}, "caller": "operator", "headers": {}, "body": null},
  "response": {"status": 200, "headers": {"content-type": "...", "x-request-id": "..."}, "body": ...}
}
```

Response headers kept: `content-type`, `link`, `x-next-after`, `idempotent-replayed`, `location`,
`x-request-id`. Numbers are written exactly as PayFlow sent them (`250000.00`, not `250000.0`), so
parse amounts as decimals (for example `json.loads(text, parse_float=Decimal)`). Ids are PayFlow's own and agree across files: a scenario's `case_file.json`, its
`outbox_command_0.json`, its `events_by_payment.json` and `index.json` all name the same payment.

## Scenarios

| Folder | What the payment shows |
|---|---|
| `settled_reconciled` | Captured, paid out, credited by the bank and matched: state `RECONCILED`, every certainty stage known, payout `LANDED`, bank line `MATCHED`, no open breaks |
| `unknown_outcome` | A refund whose provider call has an unknown outcome: the provider commits, every answer times out, lookups get 503. Outbox command `PENDING`, 2 attempts, `lastError` "No response from provider", refund still `REQUESTED` |
| `failing_webhook` | The shop answers 500 to every delivery: each event `PENDING` with 2 attempts and `lastStatusCode` 500; every attempt in `/api/webhook-attempts` |
| `open_review_case` | A chargeback after payout holds the payment: `MANUAL_REVIEW`, one `OPEN` case (`INVALID_STATE_TRANSITION`) allowing `RELEASE_PAYMENT` and `REQUIRE_REVERSAL` |
| `unmatched_bank_line` | The bank credits the payout under a wrong reference: the line sits in `SUSPENSE` (net of the provider fee), an `UNMATCHED_CREDIT` break is open, the payout stays `IN_TRANSIT` and the payment `SETTLED` |
| `propose_reversal` | Another held payment, then the maker-checker calls `propose_reversal` relies on: resolve with `REQUIRE_REVERSAL` (202 `AWAITING_APPROVAL`), the same key replayed (202, `Idempotent-Replayed: true`), the same key with another body (422 `IDEMPOTENCY_KEY_REUSED`), a second proposal (422 `RESOLUTION_ACTION_NOT_APPLICABLE`), the proposer approving (403 `FOUR_EYES_REQUIRED`), an unknown case (404), and the case file before and after |
| `agent` | The agent's own key: every allow-listed read for a held payment (200), calls outside the allow-list and approving (403 `FORBIDDEN`), and `POST /api/payment-intents/{id}/reversal-requests`: no `Idempotency-Key` (400), accepted (202, `AWAITING_APPROVAL`, `proposedBy: agent:ops-agent`), the same key replayed (202, `Idempotent-Replayed: true`), a second proposal (409 `REVERSAL_ALREADY_PROPOSED`), a payment that isn't held (422 `REVERSAL_NOT_APPLICABLE`), an unknown payment (404), and the case file after the proposal |
| `common` | Calls not tied to one payment: ledger invariants, paged lists (`limit=1`/`2`, with `Link` and `X-Next-After`), and error bodies (401, 403, 404, 400 `VALIDATION_FAILED`) |

Every payment scenario has `payment_intent`, `case_file`, `ledger_journals_by_payment`,
`outbox_by_payment` (plus `outbox_command_<n>`), `events_by_payment`, `webhook_attempts_by_payment`,
`webhook_attempts_by_event` and `review_cases_by_payment`. Scenarios with a payout add
`three_way_batch`, `ledger_journals_by_batch`, `breaks_by_batch` and `bank_lines_by_end_to_end_id`.

## Re-recording

Start PayFlow on an empty database (its README, "Local Setup"), put the operator, checker, simulator and agent
keys in `.env` (names in the script), then:

```bash
PAYFLOW_COMMIT=<payflow sha> python3 scripts/record_payflow_fixtures.py
```

It takes about a minute, replaces the files and writes a new `index.json`. Ids and timestamps change on
every run, so tests should read ids from `index.json` or from the fixture itself, never hard-code them.
