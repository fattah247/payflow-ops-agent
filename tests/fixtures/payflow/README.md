# Recorded PayFlow responses

Real responses from a local PayFlow Reliability, for the agent's recorded tests. Nothing here
is hand-written: `scripts/record_payflow_fixtures.py` produced every file, in two passes on fresh databases.

- **PayFlow commit:** `75067db` (branch `dev-feature/2026/reliability-hardening`), built from a
  clean export of that commit with `docker compose up -d --build`, each pass on an empty database.
- **Passes:** `dev-scenarios` ran PayFlow with `SPRING_PROFILES_ACTIVE=dev-scenarios`, which seeds its
  seven test scenarios and turns its background workers off; it recorded only the `dev_*` folders,
  exactly as seeded. `main` ran PayFlow's default profile and recorded everything else, so shared
  lists (ledger invariants, open breaks, pending provider calls) hold only this recorder's own
  payments. `index.json` names each scenario's pass and each pass's time.
- **Recorded:** 2026-12-18 09:41 UTC.
- **Caller:** the operator key (`ops-ana`) unless a fixture's `request.caller` says otherwise;
  everything under `agent/` and `dev_*/` uses the agent's own key (PayFlow's `AGENT` role, `agent:ops-agent`).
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
| `dev_healthy_settled` | PayFlow's seeded healthy payment: `RECONCILED`, every certainty stage known; its payout found by amount and booking date |
| `dev_missing_bank_line` | Seeded: `SETTLED` and matched by the provider, but the bank dropped the credit: one open `MISSING_CREDIT` break (treasury); no line for its net and date |
| `dev_duplicate_retry` | Seeded: creation and a refund each sent twice under one key: one refund, one provider call, `REFUND_REQUEST_REPLAYED` in the timeline |
| `dev_unknown_outcome` | Seeded: the provider reported a capture, then `FAILED`: held in `MANUAL_REVIEW`, the case allows `REQUIRE_REVERSAL` |
| `dev_missing_ledger` | Seeded: `SUCCESS` with its `CAPTURE` journal deleted: no journals, invariants report `MERCHANT_BALANCE_MISMATCH` |
| `dev_failing_webhook` | Seeded: the shop answers 500: 3 events `PENDING`, 9 attempts, all 500 |
| `dev_stuck_outbox` | Seeded: a refund queued two hours ago, never dispatched, its lease expired: `PENDING`, no `dispatchedAt`; the summary's `oldestPendingSince` two hours back |
| `settled_reconciled` | Captured, paid out, credited by the bank and matched: state `RECONCILED`, every certainty stage known, payout `LANDED`, bank line `MATCHED`, no open breaks |
| `unknown_outcome` | A refund whose provider call has an unknown outcome: the provider commits, every answer times out, lookups get 503. Outbox command `PENDING`, 2 attempts, `lastError` "No response from provider", refund still `REQUESTED` |
| `failing_webhook` | The shop answers 500 to every delivery: each event `PENDING` with 2 attempts and `lastStatusCode` 500; every attempt in `/api/webhook-attempts` |
| `open_review_case` | A chargeback after payout holds the payment: `MANUAL_REVIEW`, one `OPEN` case (`INVALID_STATE_TRANSITION`) allowing `RELEASE_PAYMENT` and `REQUIRE_REVERSAL` |
| `unmatched_bank_line` | The bank credits the payout under a wrong reference: the line sits in `SUSPENSE` (net of the provider fee), an `UNMATCHED_CREDIT` break is open, the payout stays `IN_TRANSIT` and the payment `SETTLED` |
| `propose_reversal` | Another held payment, then the maker-checker calls `propose_reversal` relies on: resolve with `REQUIRE_REVERSAL` (202 `AWAITING_APPROVAL`), the same key replayed (202, `Idempotent-Replayed: true`), the same key with another body (422 `IDEMPOTENCY_KEY_REUSED`), a second proposal (422 `RESOLUTION_ACTION_NOT_APPLICABLE`), the proposer approving (403 `FOUR_EYES_REQUIRED`), an unknown case (404), and the case file before and after |
| `agent` | The agent's own key: every allow-listed read for a held payment (200), calls outside the allow-list and approving (403 `FORBIDDEN`), and `POST /api/payment-intents/{id}/reversal-requests`: no `Idempotency-Key` (400), accepted (202, `AWAITING_APPROVAL`, `proposedBy: agent:ops-agent`), the same key replayed (202, `Idempotent-Replayed: true`), a second proposal (409 `REVERSAL_ALREADY_PROPOSED`), a payment that isn't held (422 `REVERSAL_NOT_APPLICABLE`), an unknown payment (404), and the case file after the proposal |
| `common` | Calls not tied to one payment: ledger invariants, paged lists (`limit=1`/`2`, with `Link` and `X-Next-After`), and error bodies (401, 403, 404, 400 `VALIDATION_FAILED`) |

The `dev_*` scenarios are read exactly as seeded, before anything runs a PayFlow worker; each also has
`payment_by_reference`. Every payment scenario has `payment_intent`, `case_file`, `ledger_journals_by_payment`,
`outbox_by_payment` (plus `outbox_command_<n>`), `events_by_payment`, `webhook_attempts_by_payment`,
`webhook_attempts_by_event` and `review_cases_by_payment`. Scenarios with a payout add
`three_way_batch`, `ledger_journals_by_batch`, `breaks_by_batch` and `bank_lines_by_end_to_end_id`.

## Re-recording

Put the operator, checker, simulator and agent keys in `.env` (names in the script). Then, each on an
empty database:

```bash
# PayFlow started with SPRING_PROFILES_ACTIVE=dev-scenarios (its docs/dev-scenarios.md)
PAYFLOW_COMMIT=<payflow sha> python3 scripts/record_payflow_fixtures.py dev-scenarios
# PayFlow restarted on a fresh database with its default profile
PAYFLOW_COMMIT=<payflow sha> python3 scripts/record_payflow_fixtures.py main
```

Each pass overwrites its own files and its own entries in `index.json` (delete the folders first for a
full re-record); the script refuses a database
that doesn't match the pass. Ids and timestamps change on every run, so tests read ids from
`index.json` or from the fixture itself, never hard-coded.
