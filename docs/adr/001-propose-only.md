# 001 The Agent Proposes, a Person Decides

## Context

The agent investigates payments in PayFlow, a system that moves money. Its reasoning can be wrong, and the text it reads can be written by anyone: a merchant reference, a review note, a webhook error. An agent that could move money would turn either problem into a loss.

PayFlow already has the control this needs. A reversal is a two-person decision (PayFlow ADR 018): one operator proposes, a different one approves or rejects. Programs like this agent get their own key with an `AGENT` role (PayFlow ADR 031) that reads investigation views and may ask for a reversal, nothing else.

## Decision

- The agent's one write is `propose_reversal`. It calls `POST /api/payment-intents/{id}/reversal-requests` with a note, and PayFlow records `REQUIRE_REVERSAL` as a proposal on the held payment's review case (`202`, `AWAITING_APPROVAL`). Nothing moves until a different operator approves it in PayFlow.
- The tool exists only in a run started with `--allow-proposals`. Without the flag the model isn't offered it, and the toolbox refuses a call to it. A toolbox can't even hold a write tool unless the run allows writes.
- Each call reads the case file first. A case already `AWAITING_APPROVAL` means the reversal was proposed, so nothing is sent. No `OPEN` case that allows `REQUIRE_REVERSAL` means there's nothing to propose, so nothing is sent.
- A diagnosis may carry a `proposal_id` only if PayFlow accepted that proposal in this run, and only with the `unknown_outcome_needs_reversal` class.
- The tool builds the idempotency key itself, `ops-agent-<run_id>-reversal-<payment>`, and records it in the trace. The model never chooses it: a key the model picks could change between two calls in one run, or be copied from text in a tool result. A fixed key per run and payment makes a retry after a timeout safe, because PayFlow replays the first answer. A new run gets a new key, and PayFlow's `409 REVERSAL_ALREADY_PROPOSED` stops a second proposal.
- A proposal is never hidden. If the model leaves out a proposal the run made, the answer is rejected. If PayFlow doesn't answer twice, the proposal may or may not exist, and the result says so wherever it's read: the tool result, the diagnosis summary and recommended action, the trace, the CLI and its JSON. It names the case and the key and says to check the case before proposing again.

## Consequences

Even a fooled model can't move money. The worst it can do is leave a proposal that a person rejects, and PayFlow's audit trail names the proposer as `agent:ops-agent`. A person still has to act on every fix, and the agent can't open a review case for a payment that has none.
