# PayFlow gaps

What the agent needs from PayFlow Reliability and what PayFlow serves today, read from its controllers (`../Payflow-reliability`, branch `dev-feature/2026/reliability-hardening`, commit `3788416`). This repository never changes PayFlow. Where an endpoint is missing, the agent uses what exists and the gap is listed here; a tool that cannot be served at all sits behind an interface with a stub marked `PAYFLOW GAP`.

All `/api/*` calls authenticate with an operator API key. Lists are keyset-paged (`limit`, `after`).

## Tool → endpoint map

| Tool | PayFlow endpoint(s) | Fit |
|---|---|---|
| get_transaction | `GET /api/payment-intents/{id}`; `GET /api/payment-intents/{id}/case-file` | full. The case file carries the payment, `attention` (needsAction, waitingOn, openReviewCaseIds), certainty stages, provider transactions and events, provider calls (outbox), refunds, settlement items, ledger journals, review cases, audit chain check and timeline |
| get_ledger_entries | `GET /api/ledger/journals?paymentIntentId=` or `?reference=` (exactly one); `GET /api/ledger/invariants` | full |
| get_outbox_events | `providerCalls` in the case file; `GET /api/outbox/{commandId}` | partial: see gap 1 |
| get_webhook_deliveries | `GET /api/events?paymentIntentId=` (state, status, attempts, lastStatusCode, lastError, nextAttemptAt, deliveredAt); `GET /api/webhook-endpoint` | partial: see gap 2 |
| find_statement_lines | `GET /api/bank/lines?endToEndId=&statementId=&status=`; `GET /api/bank/statements` | partial: see gap 3 |
| get_reconciliation_status | `GET /api/reconciliation/breaks?status=&category=&batchId=`; `GET /api/reconciliation/three-way/batches/{batchId}`; certainty stages in the case file | full for batches and breaks |
| propose_reversal | `GET /api/payment-intents/{id}/case-file` → `attention.openReviewCaseIds`; `POST /api/review-cases/{id}/resolve` `{"action":"REQUIRE_REVERSAL","note":...}` with `Idempotency-Key` → 202 `AWAITING_APPROVAL` | partial: see gap 4 |

## Gaps

1. **No outbox filter by payment.** `GET /api/outbox` filters only by `status`. The agent reads a payment's provider calls from the case file instead. Wanted: `GET /api/outbox?paymentIntentId=`.
2. **No per-attempt webhook delivery log.** `/api/events` gives the latest attempt (count, last status code, last error, next attempt), not each attempt with its time and response. The agent works from the latest attempt. Wanted: `GET /api/events/{eventId}/attempts`.
3. **Bank lines can't be searched by amount or date range.** `/api/bank/lines` filters by `endToEndId`, `statementId` and match status. `find_statement_lines(reference, amount, date range)` calls PayFlow with `endToEndId` when a reference is given, otherwise pages `status=UNMATCHED` lines and filters amount and booking date in the client (bounded pages). Wanted: `amount`, `bookedFrom`, `bookedTo` query parameters.
4. **A reversal can be proposed only on an existing review case.** Maker-checker lives on review cases (ADR 018): resolving with `REQUIRE_REVERSAL` records a proposal and a different operator approves (`/approve`) or rejects (`/reject-proposal`); the proposer approving gets `403 FOUR_EYES_REQUIRED`. There is no endpoint to open a review case for a payment that has none. `propose_reversal` therefore refuses when `openReviewCaseIds` is empty and tells the operator to open a case in PayFlow. Wanted: `POST /api/review-cases` for a payment, reason `REVERSAL_PROPOSED`.
5. **No dedicated agent operator.** PayFlow's local config has two operators (`ops-ana`, `ops-budi`). The agent's proposals should be made by an operator of their own so either human can approve them and the audit chain names the agent. Locally the agent uses `ops-ana` and `ops-budi` checks. Wanted: an `ops-agent` operator key with proposal rights only.

Not a gap: `resolve` already accepts an optional `Idempotency-Key` (PayFlow's `IdempotencyFilter` covers every `POST /api/*` except payment and refund creation, merchant onboarding and webhook endpoints), so every proposal carries one.
