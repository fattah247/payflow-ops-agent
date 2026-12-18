# PayFlow gaps

What the agent needs from PayFlow Reliability and what PayFlow serves, read from its controllers at commit `9213724` (branch `dev-feature/2026/reliability-hardening`). This repository never changes PayFlow. Where an endpoint is missing, the agent uses what exists and the gap is listed here; a tool that cannot be served at all sits behind an interface with a stub marked `PAYFLOW GAP`.

## Access

The agent has its own key with PayFlow's `AGENT` role (ADR 031 there), sent in the `Authorization` header and named `agent:ops-agent` in PayFlow's audit trail. That role reads an allow-list of investigation views and may ask for a reversal; every other call answers 403, and it can never approve. Lists are keyset-paged (`limit`, `after`).

## Tool → endpoint map

| Tool | PayFlow endpoint(s) | Fit |
|---|---|---|
| get_transaction | `GET /api/payment-intents/{id}`; `GET /api/payment-intents/{id}/case-file` | full. The case file carries the payment, `attention` (needsAction, waitingOn, openReviewCaseIds), certainty stages, provider transactions and events, provider calls, refunds, settlement items, ledger journals, review cases, audit chain check and timeline |
| get_ledger_entries | `GET /api/ledger/journals?paymentIntentId=` or `?reference=` (exactly one) | full |
| get_outbox_events | `GET /api/outbox?paymentIntentId=` (oldest first); `GET /api/outbox/{commandId}` | full |
| get_webhook_deliveries | `GET /api/events?paymentIntentId=` (event status, attempts, next attempt); `GET /api/webhook-attempts?paymentIntentId=` (one row per attempt: status code or error, duration, event status after it) | full |
| find_statement_lines | `GET /api/bank/lines?endToEndId=&statementId=&status=`; `GET /api/bank/statements` | partial: see gap 1 |
| get_reconciliation_status | `GET /api/reconciliation/breaks?status=&category=&batchId=`; `GET /api/reconciliation/three-way/batches/{batchId}`; certainty stages in the case file | full |
| propose_reversal | `POST /api/payment-intents/{id}/reversal-requests` with `{"note": "<reason>"}` and a required `Idempotency-Key` | full. 202 returns the review case awaiting approval; a retry with the same key replays it; 409 `REVERSAL_ALREADY_PROPOSED`; 422 `REVERSAL_NOT_APPLICABLE` when the payment isn't held or nothing was captured. A different operator approves or rejects in PayFlow |

## Gaps

1. **Bank lines can't be searched by amount or date range.** `/api/bank/lines` filters by `endToEndId`, `statementId` and match status (`MATCHED`, `SUSPENSE`, `RETURN`, `CLEARED`). `find_statement_lines(reference, amount, date range)` calls PayFlow with `endToEndId` when a reference is given; otherwise it pages the newest lines (or the given match status, usually `SUSPENSE` for unexplained lines) and filters amount and booking date in the agent, up to a page cap, answering `complete: false` when the cap stops it. Wanted: `amount`, `bookedFrom` and `bookedTo` query parameters.
