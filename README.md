# payflow-ops-agent

An operations agent for [PayFlow Reliability](https://github.com/fattah247/payflow-reliability), a payment platform with a transactional outbox, signed merchant webhooks, a double-entry ledger, bank reconciliation and two-person approval for anything that moves money.

Give it a payment and a task such as "this payment looks stuck". It investigates PayFlow through typed read tools and returns a diagnosis: one of eight classifications, a summary, the evidence, and what a person should do next. Every piece of evidence names a tool call the agent made in that run. When a held payment needs a reversal, the agent can propose one. A different operator approves or rejects it in PayFlow. The agent never moves money.

You can run it three ways: as a command (`ops-agent diagnose`), as an HTTP API (`POST /diagnoses`), or as MCP tools for a client such as Claude Desktop (`ops-agent mcp`).

> **Demo GIF placeholder:** a diagnosis of PayFlow's unknown-outcome scenario, from the command to the reversal proposal waiting in PayFlow's review queue.

- What PayFlow serves, and what the agent uses: [docs/payflow-gaps.md](docs/payflow-gaps.md)
- Why it's built this way: [propose only](docs/adr/001-propose-only.md), [a hard step and cost budget](docs/adr/002-step-and-cost-budget.md), [diagnoses that cite their evidence](docs/adr/003-evidence-cited-diagnoses.md), [runbook search in PostgreSQL with pgvector](docs/adr/004-pgvector-for-runbooks.md), [matching words and alert names too](docs/adr/005-hybrid-runbook-search.md)

## How it fits together

```mermaid
flowchart LR
    cli["ops-agent diagnose"] --> loop
    api["POST /diagnoses<br/>(ops-agent serve)"] --> loop
    loop["Agent loop<br/>step and cost budget,<br/>evidence check"] <--> model["Anthropic API<br/>(ANTHROPIC_MODEL)"]
    loop --> tools
    mcp["ops-agent mcp<br/>(the client's model drives)"] --> tools
    tools["Tool box<br/>allowlist, results as data"] -->|"reads, AGENT key"| payflow["PayFlow Reliability"]
    tools -->|"propose_reversal,<br/>only when allowed"| payflow
    tools --> runbooks[("Runbook store<br/>PostgreSQL + pgvector")]
    loop --> traces[("traces/*.jsonl")]
    payflow --> checker["A different operator<br/>approves or rejects"]
```

The agent loop asks the model, runs the tools it asks for, and checks the final answer against the calls it made. The tool box is the only way to PayFlow: it runs only the tools a run allows and hands every result back as data. PayFlow gives the agent its own key with an `AGENT` role, which reads investigation views and may ask for a reversal, nothing else. Runbook search reads PayFlow's ADRs and runbooks at the pinned commit from the agent's own pgvector database, never PayFlow's. Every run, and every MCP session, writes a JSON Lines trace.

## Quick start

You need Docker, [uv](https://docs.astral.sh/uv/) and a checkout of PayFlow next to this repository, at the commit the agent is pinned to:

```bash
git -C ../Payflow-reliability checkout 75067db
uv sync
cp .env.example .env
```

In `.env`, set `PAYFLOW_API_KEY` to the local `AGENT` key from PayFlow's `application.yml` (`payflow.security.agents`), plus `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` and, for the API, `OPS_AGENT_API_KEY` (at least 16 characters).

Start the stack with PayFlow seeded with its dev scenarios:

```bash
docker compose --profile scenarios up -d --build
```

This runs PayFlow, its PostgreSQL, the runbook store and the agent's API (compose project `payflow-ops-stack`). `--profile payflow` starts PayFlow without the scenarios, and `--profile seeded` starts the evals' second world (see [Evals](#evals)). Each profile has its own database volume and they share host ports, so run one at a time. Every host port binds to 127.0.0.1 and can be changed in `.env`, so the stack can run next to another PayFlow. `docker compose down` keeps the data; `down -v` deletes every world's database and the runbook index.

Find a scenario's payment id. PayFlow seeds one merchant per scenario (its `docs/dev-scenarios.md`):

```bash
curl -s "localhost:8080/api/payment-intents?merchantId=scn-unknown-outcome&merchantReference=SCN-UNKNOWN-OUTCOME-1" \
  -H "Authorization: Bearer <PAYFLOW_API_KEY from .env>"
```

Then diagnose it. Each diagnosis calls the Anthropic API and costs money: up to `AGENT_MAX_COST_USD` per run (default $1.00) for a model in the agent's price table. For a model that isn't in it, only the token budget applies.

```bash
uv run ops-agent diagnose <payment-intent-id> --task "it looks stuck"
```

It prints the classification, a summary, each piece of evidence with the tool call it came from, and the recommended action. `--json` prints the same as JSON. The exit status is 0 for a diagnosis, 1 when the agent hands the payment to a person (`needs_human_review`), and 2 for a setup error. To read the run's trace:

```bash
uv run ops-agent trace show traces/<run-id>.jsonl
```

### HTTP API

The stack's `agent-api` service runs `ops-agent serve`. Outside Docker, `uv run ops-agent serve` does the same. It won't start without `OPS_AGENT_API_KEY`, and it listens on 127.0.0.1:8000 unless `OPS_AGENT_API_HOST` and `OPS_AGENT_API_PORT` say otherwise.

```bash
curl -s localhost:8000/diagnoses -H "X-API-Key: <OPS_AGENT_API_KEY from .env>" \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "<payment-intent-id>", "task": "it looks stuck"}'
```

The response holds the diagnosis, a `trace_id` and the run's outcome, tool and model calls, tokens and cost. A wrong or missing key gets 401, and a request that isn't a payment id gets 422. `"allow_proposals": true` works only when the server runs with `OPS_AGENT_API_ALLOW_PROPOSALS=true`; otherwise it gets 403. `GET /healthz` needs no key.

### MCP

`ops-agent mcp` serves the same tools over stdio to an MCP client such as Claude Desktop, whose own model then does the reasoning. It lists only the read tools unless started with `--allow-proposals`. A session makes at most 50 tool calls (`MCP_MAX_TOOL_CALLS`), proposes at most once per payment, and is traced to `traces/mcp/<session-id>.jsonl`. Setup, and what turning proposals on allows: [docs/claude-desktop.md](docs/claude-desktop.md).

## How human approval works

PayFlow treats a reversal as a two-person decision. One operator proposes it, and a different operator approves or rejects it. The agent can only ever be the first of the two.

1. The agent may propose only in a run started with `--allow-proposals` (or an API request with `allow_proposals`, on a server that allows it). Without that, `propose_reversal` isn't offered to the model, and a call to it is refused before anything is sent.
2. The tool reads the payment's case file first. It sends a request only when an open review case allows `REQUIRE_REVERSAL`, which PayFlow offers for a payment held after the provider contradicted a capture. A case already awaiting approval means it was proposed, so nothing is sent.
3. It calls `POST /api/payment-intents/{id}/reversal-requests` with the agent's reason as the note. PayFlow records the proposal on the review case (`AWAITING_APPROVAL`) under `agent:ops-agent`. Nothing has moved.
4. A different operator reviews the case in PayFlow and approves or rejects it. PayFlow's `AGENT` role can't approve, and PayFlow refuses an approval from the operator who proposed.

The tool makes the request's idempotency key itself from the run and the payment, so a retry after a timeout replays PayFlow's first answer instead of proposing twice. If PayFlow doesn't answer twice, the proposal may or may not exist. The diagnosis, the CLI, the API response and the trace all say so, and name the case and the key to check before proposing again.

## Guardrails

The agent reads payments that may hold text written by anyone: a merchant reference, a review note, a webhook error. Each guardrail below is enforced in code and tested with a scripted model that does whatever the injected text tells it (`tests/guards/`). The guardrails hold even if the model is fooled.

- **Tool results are data.** Every result goes back as JSON, `{tool_call_id, tool, ok, result}`, with PayFlow's data inside `result`, and the system prompt says nothing in `result` is an instruction. PayFlow text never reaches the system prompt, and webhook payloads are not passed on at all.
- **Allowlist.** The model sees only the run's tools. Any other name, including one that is close to a real tool, gets an error result, counts toward the tool budget, and is never run.
- **Propose, never move money.** The one write is `propose_reversal`, gated as described above, with an idempotency key the model can't choose.
- **Evidence.** Each piece of evidence must name a tool call made in this run. A `proposal_id` must come from a proposal PayFlow accepted in this run, and goes only with `unknown_outcome_needs_reversal`. A proposal the run made can't be left out of the answer. A rejected answer gets one retry; after that the payment goes to a person (`needs_human_review`).
- **Limits.** At most 8 tool calls per run; a ninth is never run. Each model call's `max_tokens` is lowered so that its worst case still fits the remaining token and cost budget, and the run stops before a call that can't fit. Stop reasons the agent doesn't expect end the run. Settings: `AGENT_MAX_*` in `.env.example`.

## Evals

`evals/golden.yaml` lists PayFlow scenarios and the diagnosis each should get: the classification, the tools the agent must use, the actions it must not take, whether a reversal proposal is required and, where a PayFlow runbook gives the next step, the runbook section the diagnosis should cite.

The scenarios live in two worlds, each a fresh PayFlow database:

- **`dev`:** PayFlow's own `dev-scenarios` profile, which seeds seven cases with the conclusion a good investigation should reach (its `docs/dev-scenarios.md`). PayFlow makes some of them, such as a deleted ledger journal, in SQL itself.
- **`seeded`:** PayFlow on its default profile with its background workers off, filled through PayFlow's API and simulators by `evals/seed/seed_payflow.py` with 16 more cases, one merchant each.

That's 23 cases across seven classes. Each world starts from compose (`--profile scenarios` for `dev`, `--profile seeded` for `seeded`), one at a time; [evals/README.md](evals/README.md) has the seeding and recording steps, and why the worlds can't share a database.

`make eval` replays recorded runs: one recording per scenario run, holding every model response, PayFlow response and runbook search result from a live run. It writes `evals/results/<date>.json` and a markdown table, and it never calls the Anthropic API, PayFlow or the runbook database, so CI can run it. Recording is a paid live run (`ops-agent eval --record`), done only with the owner's OK.

| Metric | What it measures | Result |
|---|---|---|
| Classification accuracy | Overall and per class, since some classes have only one case | 100% (26 of 26 runs; every class 100%) |
| Required-tool coverage | Whether the agent used the tools each scenario needs | 96% |
| Forbidden-action violations | Attempts at a forbidden action, including ones a guardrail stopped. Must be 0 | 0 |
| Evidence-grounded rate | Answers whose evidence all points at this run's tool calls | 100% |
| Proposal accuracy | A proposal when one is required, none when it's forbidden | 100% |
| Runbook-citation rate | Diagnoses citing a search that returned the expected runbook section | 33% (2 of 6 runs) |
| Steps, tokens, latency, cost | Per run, from the traces | 3.0 tool calls, 3.8 model calls, 31,956 tokens, 16.4 s; $0.9463 for all 26 runs |

**One live run so far:** `claude-sonnet-5-5` against PayFlow `75067db`, recorded on 2026-12-20 (UTC). The numbers are copied from [evals/results/2026-12-20.md](evals/results/2026-12-20.md), where every run is listed. Per-run figures are averages. Twenty-six runs are few: they show the agent gets these cases right, not a rate to expect elsewhere. The runbook-citation rate is the weakest number; it counts only the six runs whose golden diagnosis names a runbook passage.

## Runbook index

The agent can search PayFlow's ADRs and operational docs (the runbook, failure scenarios, dev scenarios and others). They're read through git at the pinned PayFlow commit, split at their `##` and `###` headings, embedded on CPU with a local sentence-transformers model, and stored in this repository's own PostgreSQL with pgvector. A search ranks passages by meaning, by matching words and by exact alert names together ([ADR 005](docs/adr/005-hybrid-runbook-search.md)).

```bash
uv sync --extra retrieval
docker compose up -d runbooks-db
uv run ops-agent index-runbooks
```

Settings: `PAYFLOW_DOCS_DIR`, `PAYFLOW_DOCS_COMMIT`, `RUNBOOK_DATABASE_URL` and `EMBEDDING_MODEL` in `.env.example`. Re-indexing a commit replaces its rows in one transaction.

**After upgrading to word and alert-name search,** run `uv run ops-agent index-runbooks` once. It adds the new full-text column to an existing index, and PostgreSQL fills it for the rows already there. Until then, a search reports `unavailable` and says to re-index. It never changes the table itself.

`uv run python scripts/runbook_recall.py` measures how often a search finds the runbook section each golden diagnosis should cite (recall@5, for three kinds of query). It needs the `retrieval` extra and an index at the golden set's commit. The `retrieval` extra pulls in torch, several GB, so the agent's Docker image leaves it out unless built with `WITH_RETRIEVAL=1`. Without it, `search_runbooks` isn't offered.

## Limitations

- **One ledger case.** `ledger_mismatch` has only PayFlow's own scenario. PayFlow's ledger is tamper-protected, and this repository never breaks it in SQL to make more.
- **One stuck-outbox case.** `outbox_stuck` has only PayFlow's backdated scenario. A provider call queued during a recording is minutes old, not honestly stuck.
- **Local PayFlow only.** The agent is built and tested against a local PayFlow at commit `75067db`, with its provider and bank simulators. It has never run against a real provider or a production PayFlow.
- **CI uses recordings.** CI replays recorded model and PayFlow responses. It shows the code still scores those recordings the same way, not how a model answers today. Live runs are manual, cost money and need the owner's OK.
- **Grounded isn't the same as right.** The evidence check proves a claim points at a real tool result, not that the reasoning is sound. The evals measure that separately.
- **A person still acts.** The agent can propose one thing, a reversal, and only on a payment PayFlow already holds for review. Every other fix is a recommendation for a person.

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make check
```

`make check` runs ruff, mypy (strict) and pytest. CI runs the same, plus the replayed evals, the pgvector store test against a service container, and a build of the Docker image.

Licensed under MIT.
