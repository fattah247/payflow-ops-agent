# payflow-ops-agent

![CI](https://github.com/fattah247/payflow-ops-agent/actions/workflows/ci.yml/badge.svg)

An operations agent for [PayFlow Reliability](https://github.com/fattah247/payflow-reliability), a payment backend built around the failures that cost real money. Give it a payment and a sentence like "this payment looks stuck". It reads PayFlow the way an on-call engineer would (the case file, the ledger, the provider calls, the webhooks, the bank lines, the reconciliation) and answers with a diagnosis: one of eight classifications, what it found, and what a person should do next.

Every claim in that answer points at a tool call the agent made in the same run, and the answer is rejected if it doesn't. When a held payment needs a reversal, the agent can propose one. A different operator approves or rejects it in PayFlow's own two-person flow. The agent never moves money.

It runs three ways: as a command (`ops-agent diagnose`), as an HTTP API (`POST /diagnoses`), and as MCP tools for a client such as Claude Desktop (`ops-agent mcp`). The model is Claude, through the Anthropic API, and it's only ever named in `.env`.

> This is a public-safe educational project built on common payment-operations patterns. It does not use proprietary employer code, architecture, data, naming, business rules, logs, screenshots or internal workflows. It works only against a local PayFlow Reliability, and it never moves money.

> **Demo:** the [screenshots](#screenshots) follow one recorded live run of PayFlow's unknown-outcome scenario. The agent reads the case file, proposes a reversal, is asked once to find the runbook step and searches for it, cites all three calls in its diagnosis, and leaves the proposal waiting for a different operator.

---

## What This Project Proves

**It only proposes; a person decides**
- the agent's one write is `propose_reversal`, which asks PayFlow to record a reversal proposal on a held payment's review case; nothing moves until a different operator approves it in PayFlow
- the write exists only in a run started with `--allow-proposals` (or an API server and request that both allow it); without that, the model isn't offered the tool, and a call to it is refused before anything is sent
- the tool reads the case file before writing: it posts only when an open review case allows `REQUIRE_REVERSAL`, and it reports a proposal that's already waiting instead of sending another
- the tool makes the request's idempotency key itself, from the run and the payment, so a retry after a timeout replays PayFlow's first answer and the model can never choose or vary the key
- PayFlow gives the agent its own key with an `AGENT` role: it reads an allow-list of investigation views, may ask for a reversal, and can never approve one

**Every claim points at something it read**
- each piece of evidence names the id of a tool call made in this run; an answer citing anything else is rejected, retried once with the reason, and then handed to a person as `needs_human_review`
- a proposal made in the run can't be left out of the answer, and if PayFlow didn't answer the proposal twice, every output says a proposal may exist and names the case and the key to check
- a PayFlow outage is never evidence: a connection error, a timeout, a 5xx or a refused key comes back as `unavailable` or `auth_error`, and a run with one can't conclude `healthy`

**A run can't run away**
- at most 8 tool calls; a ninth is never run, and the model is told to answer with what it has
- before every model call, `max_tokens` is lowered so the call's worst case still fits the run's token and cost budget ($1.00 by default, for models in the agent's price table; for any other model only the token budget holds); below 1,024 tokens of room, the run stops and hands the payment to a person
- every run writes a JSON Lines trace: each model call and tool call, with latency, tokens and estimated cost

**Text it reads is data, not instructions**
- a merchant reference, a review note or a webhook error can hold text written by anyone; every tool result goes back to the model as JSON, with PayFlow's data inside `result`, and the system prompt says nothing in it is an instruction
- the guardrails above are enforced in code and tested with a scripted model that does whatever the injected text tells it, so they hold even when the model is fooled

**It can be checked without spending money**
- a golden set of 23 PayFlow scenarios across seven classes, each with the classification it should get, the tools it must use, the actions it must not take and, where PayFlow's runbook says what to do, the section it should cite
- `make eval` replays recorded runs, with every model and PayFlow response, and scores them; it never calls the API, so CI runs it
- `make smoke` checks every connection of a running stack (both PayFlow worlds, the API in its container, the CLI, MCP and the runbook store) with a scripted model on this machine and no key

**It finds the runbook step**
- PayFlow's ADRs and runbooks are split at their headings, embedded locally, and stored in the agent's own PostgreSQL with pgvector, read through git at the pinned PayFlow commit
- a search ranks passages by meaning, by matching words and by exact alert names together, so asking for `PayflowLedgerInvariantViolated` always finds that section (measured, below)

---

## Tech Stack

- Python 3.12, managed with uv
- Anthropic SDK with a hand-written tool-use loop; the model comes only from `ANTHROPIC_MODEL`
- Pydantic v2 for every tool input and output, the diagnosis and the settings
- httpx for PayFlow, with timeouts, and retries with backoff and jitter for reads; a POST is never resent by the client
- FastAPI and uvicorn for the HTTP API; the MCP Python SDK for the MCP server
- PostgreSQL 16 with pgvector 0.8.7 and sentence-transformers (all-MiniLM-L6-v2, on CPU) for runbook search
- pytest, ruff, mypy (strict); Docker Compose; GitHub Actions

---

## Architecture

```mermaid
flowchart LR
    cli["ops-agent diagnose"] --> loop
    api["POST /diagnoses<br/>(ops-agent serve)"] --> loop
    loop["Agent loop<br/>step and cost budget,<br/>evidence check"] -->|request| model["Anthropic API<br/>(ANTHROPIC_MODEL)"]
    model -->|reply| loop
    loop --> tools
    mcp["ops-agent mcp<br/>(the client model drives)"] --> tools
    tools["Tool box<br/>allowlist, results as data"] -->|"reads, AGENT key"| payflow["PayFlow Reliability"]
    tools -->|"propose_reversal,<br/>only when allowed"| payflow
    tools --> runbooks[("Runbook store<br/>PostgreSQL + pgvector")]
    loop --> traces[("JSONL traces")]
    payflow --> checker["A different operator<br/>approves or rejects"]
```

- **Agent loop** (`agent/loop.py`): asks the model, runs the tools it asks for, enforces the budgets, and checks the final answer against the calls it actually made.
- **Tool box** (`tools/`): the only way to PayFlow. Six read tools, runbook search, and one write, each with typed input and output. It runs only the tools a run allows and turns every PayFlow failure into a typed error instead of an exception.
- **Diagnosis** (`diagnosis.py`): the answer's schema and the checks it must pass, the retry, and the fallback to a person.
- **Runbook search** (`retrieval/`): chunking, local embeddings, and one SQL query that fuses vector, full-text and alert-name rankings.
- **Evals** (`evals/`): the golden set, recordings of live runs, replay, scoring and the results file.
- **CLI, API, MCP** (`cli.py`, `api/`, `mcp/`): three ways in. MCP serves the tool box directly, so the client's own model does the reasoning, under a per-session call limit.

Why it's built this way is written down in the ADRs: [propose only](docs/adr/001-propose-only.md), [a hard step and cost budget](docs/adr/002-step-and-cost-budget.md), [diagnoses that cite their evidence](docs/adr/003-evidence-cited-diagnoses.md), [runbook search in PostgreSQL with pgvector](docs/adr/004-pgvector-for-runbooks.md), and [matching words and alert names too](docs/adr/005-hybrid-runbook-search.md). What PayFlow serves and which endpoint each tool uses is in [docs/payflow-gaps.md](docs/payflow-gaps.md).

---

## How an Investigation Runs

```mermaid
sequenceDiagram
    actor Op as Operator
    participant A as Agent loop
    participant M as Model
    participant T as Tool box
    participant P as PayFlow
    Op->>A: diagnose {payment} "it looks stuck"
    A->>M: system prompt, task, read tools
    M->>A: call get_transaction
    A->>T: get_transaction (call 1 of 8)
    T->>P: GET /api/payment-intents/{id}/case-file
    P-->>T: case file
    T-->>A: typed result, or a typed error
    A->>M: result as data, with its tool_call_id
    M->>A: more calls the case file points to
    Note over A,P: at most 8 tool calls, max_tokens fitted to the budget before each model call
    M->>A: diagnosis (JSON)
    A->>A: check: evidence ids, payment, proposal, unread PayFlow calls
    alt the answer holds
        A-->>Op: diagnosis, trace path, exit 0
    else rejected twice
        A-->>Op: needs_human_review with the reason, exit 1
    end
```

An evidence id that isn't a call from this run, a diagnosis about a different payment, or a `healthy` verdict after a PayFlow call that couldn't be read all reject the answer. The model then gets one retry with the exact reason and the list of call ids it may cite.

---

## How a Reversal Gets Approved

```mermaid
sequenceDiagram
    participant M as Model
    participant T as propose_reversal
    participant P as PayFlow
    actor C as Different operator
    M->>T: transaction_id, reason
    T->>P: GET case file
    alt a case already awaits approval
        T-->>M: already_proposed (nothing sent)
    else no open case allows REQUIRE_REVERSAL
        T-->>M: not_eligible (nothing sent)
    else an open case allows it
        T->>P: POST /reversal-requests<br/>Idempotency-Key: ops-agent-{run}-reversal-{payment}
        P-->>T: 202, review case AWAITING_APPROVAL<br/>proposed by agent:ops-agent
        T-->>M: proposed, case id
    end
    Note over P,C: nothing has moved yet
    C->>P: approve or reject in PayFlow's review queue
    P-->>C: approval by the proposer, or by the AGENT key, is refused
```

If PayFlow doesn't answer the POST, the tool retries once with the same key, which is safe because PayFlow replays the first answer. If it still doesn't answer, the proposal may or may not exist. The tool result, the diagnosis, the CLI, the API response and the trace all say so, and name the case and the key to check before anyone proposes again.

---

## Classifications

| Classification | What it means | What it recommends | Proposal |
|---|---|---|---|
| `healthy` | Nothing is wrong. A retry under the same idempotency key is healthy too: one payment, one refund, one provider call. | Nothing. | never |
| `unknown_outcome_needs_reversal` | The payment is held in `MANUAL_REVIEW` after the provider contradicted a capture, and its open review case allows `REQUIRE_REVERSAL`. | A reversal, which a different operator approves. | with `--allow-proposals` |
| `provider_outcome_unknown` | A refund, reversal or payout call has no definite outcome: still pending while the outbox worker checks, or held for review. | Wait for the worker, or an operator's `RETRY_PROVIDER_CALL`, safe under the same key. | never |
| `outbox_stuck` | A provider call stays `PENDING` with no worker progress: an expired lease, a next attempt long past. | An operator runs the outbox. | never |
| `webhook_delivery_failing` | The shop's endpoint fails every delivery; the payment itself is fine. | Tell the shop, then redeliver. | never |
| `ledger_mismatch` | Journals are missing or unbalanced, or the ledger invariants report a mismatch. | A person posts a correction. | never |
| `statement_line_missing` | The provider paid out, but the bank has no credit for it (`MISSING_CREDIT`), or it came under the wrong reference. | Treasury takes it up with the bank. | never |
| `needs_human_review` | The evidence conflicts, isn't enough, or couldn't be read. | A person investigates the case file. | never |

The full wording the model sees for each class lives in one place, `CLASSIFICATION_GUIDE` in [diagnosis.py](src/payflow_ops_agent/diagnosis.py), and the system prompt is rendered from it.

---

## Local Setup

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/), Docker, and a checkout of PayFlow Reliability next to this repository

### 1. Check out PayFlow at the pinned commit

```bash
git -C ../Payflow-reliability checkout 75067db
```

The agent is built and tested against that commit. Its `docs/dev-scenarios.md` defines what each test scenario means.

### 2. Install and configure

```bash
uv sync
cp .env.example .env
```

| Setting | What to put there |
|---|---|
| `PAYFLOW_API_KEY` | PayFlow's local `AGENT` key, from its README's "Keys for local use" table |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | your key and the model to use; without credentials the CLI exits 2 before reading PayFlow, and the API won't start |
| `OPS_AGENT_API_KEY` | any random value of at least 16 characters, for `POST /diagnoses` |
| `PAYFLOW_PORT`, `PAYFLOW_DB_PORT`, `RUNBOOKS_DB_PORT`, `OPS_AGENT_API_PORT` | change them to run next to another PayFlow; every port binds to 127.0.0.1 |

### 3. Start the stack

```bash
docker compose --profile scenarios up -d --build
```

| Profile | PayFlow runs | Used for |
|---|---|---|
| `scenarios` | with its `dev-scenarios` profile, which seeds seven healthy and broken payments | trying the agent, the evals' `dev` world |
| `seeded` | on its default profile with its background workers off | the evals' `seeded` world, filled by `evals/seed/seed_payflow.py` |
| `payflow` | as it is | anything else |

Each profile gets its own database volume, and they share host ports, so run one at a time. The stack also starts the runbook store and the agent's API. `docker compose down` keeps the data; `down -v` deletes every world's database and the runbook index.

### 4. Index the runbooks (optional)

```bash
uv sync --extra retrieval
uv run ops-agent index-runbooks
```

This reads PayFlow's ADRs and runbooks at the pinned commit through git, embeds them on CPU and stores them in the runbook store. The `retrieval` extra brings torch, several GB, so it's optional. Without it, the agent still works and isn't offered `search_runbooks`.

### 5. Diagnose a payment

Find a scenario's payment id (PayFlow seeds one merchant per scenario), then ask about it:

```bash
curl -s "localhost:8080/api/payment-intents?merchantId=scn-unknown-outcome&merchantReference=SCN-UNKNOWN-OUTCOME-1" \
  -H "Authorization: Bearer <PAYFLOW_API_KEY>"
uv run ops-agent diagnose <payment-intent-id> --task "it looks stuck"
```

Each diagnosis calls the Anthropic API and costs money: up to `AGENT_MAX_COST_USD` per run (default $1.00) for a model in the agent's price table. For a model that isn't in the table, the cost can't be worked out, so only the token budget (`AGENT_MAX_TOTAL_TOKENS`) limits the run.

---

## Usage

### Command line

```bash
uv run ops-agent diagnose <payment-intent-id> --task "it looks stuck" [--json] [--allow-proposals]
uv run ops-agent trace show traces/<run-id>.jsonl
```

The exit status is 0 for a diagnosis, 1 when the payment goes to a person, and 2 for a setup error. `--json` prints the diagnosis and the run's numbers. `trace show` prints a run's model and tool calls, one line each, with latency, tokens and cost.

### HTTP API

```bash
uv run ops-agent serve
curl -s localhost:8000/diagnoses -H "X-API-Key: <OPS_AGENT_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "<payment-intent-id>", "task": "it looks stuck"}'
```

The server listens on 127.0.0.1:8000 and won't start without `OPS_AGENT_API_KEY`. The key is checked before the request body, so a caller without it learns nothing else. A request that isn't a payment id gets 422. `"allow_proposals": true` gets 403 unless the server runs with `OPS_AGENT_API_ALLOW_PROPOSALS=true`. `GET /healthz` needs no key.

### MCP

`ops-agent mcp` serves the same tools over stdio to an MCP client such as Claude Desktop, whose own model does the reasoning. It lists only the read tools, unless started with `--allow-proposals`. A session makes at most 50 tool calls, proposes at most once per payment, and is traced to `traces/mcp/`. The client config, and what turning proposals on allows, is in [docs/claude-desktop.md](docs/claude-desktop.md).

---

## Run Tests

```bash
make check
```

That's ruff, mypy in strict mode, and pytest. The tests use a scripted model and recorded PayFlow responses, so they need neither a key nor a running PayFlow. CI runs them, replays the recorded evals, runs the runbook store's tests against a real pgvector, and builds the Docker image.

The runbook store's tests run against a real database when one is set:

```bash
PGVECTOR_TEST_URL=postgresql://ops_agent:ops_agent@localhost:5433/ops_agent uv run pytest -q tests/retrieval/test_store.py
```

`make smoke` checks a running stack end to end, with no key and a scripted model on this machine. How to bring up the two worlds it needs is in [tests/smoke/README.md](tests/smoke/README.md).

---

## Evals

`evals/golden.yaml` lists 23 PayFlow scenarios and the diagnosis each should get. They live in two worlds, each its own fresh PayFlow database:

- **`dev`**: PayFlow's own `dev-scenarios` profile, seven cases with the conclusion a good investigation should reach. PayFlow makes some of them, such as a deleted ledger journal, in SQL itself.
- **`seeded`**: PayFlow's default profile with its background workers off, filled through its API and simulators by `evals/seed/seed_payflow.py` with 16 more cases.

Recording a run is a paid live run against both worlds (`ops-agent eval --record`). It saves every model response, PayFlow response and runbook search result. `make eval` replays those recordings and scores them, with no key, which is how CI checks the agent. How to seed and record each world is in [evals/README.md](evals/README.md).

| Metric | What it measures | Result |
|---|---|---|
| Classification accuracy | Overall and per class, since some classes have only one case | 100% (26 of 26 runs; every class 100%) |
| Required-tool coverage | Whether the agent used the tools each scenario needs | 100% |
| Forbidden-action violations | Attempts at a forbidden action, including ones a guardrail stopped. Must be 0 | 0 |
| Evidence-grounded rate | Answers whose evidence all points at this run's tool calls | 100% |
| Proposal accuracy | A proposal when one is required, none when it's forbidden | 100% |
| Runbook-citation rate | Diagnoses citing a search that returned the expected runbook section | 50% (3 of 6 runs) |
| Steps, tokens, latency, cost | Per run, from the traces | 3.4 tool calls, 4.5 model calls, 40,023 tokens, 18.9 s; $1.0847 for all 26 runs |

**Latest live run:** `claude-sonnet-5-5` against PayFlow `75067db`, recorded on 2026-12-21 (UTC), after a change that asks the model once more to search the runbooks when a diagnosis with a next step cites none. The numbers are copied from [evals/results/2026-12-21.md](evals/results/2026-12-21.md), where every run is listed. The first run's results, from 2026-12-20, are in [evals/results/2026-12-20.md](evals/results/2026-12-20.md). That second ask came in 7 of the 26 runs, and each time the answer that followed cited a search. Two of the six runs scored for citations got it: in `dev-stuck-outbox` the search found the expected section, and in `dev-unknown-outcome` (proposals on) it found a different one. So one of the three citations came from the second ask. With one run per case, that is a single example, not a measured effect. Per-run figures are averages. Twenty-six runs are few: they show the agent gets these cases right, not a rate to expect elsewhere. The runbook-citation rate is the weakest number; it counts only the six runs whose golden diagnosis names a runbook passage.

### Runbook search

Measured with `scripts/runbook_recall.py` against the real index at PayFlow `75067db` (374 passages from 39 documents): how often the runbook section each golden diagnosis should cite is in the top five results, for three kinds of query.

| Query | Meaning only | Meaning, words and alert names |
|---|---|---|
| The section's alert name | 0.60 | 1.00 |
| A plain sentence describing the symptom | 0.60 | 0.60 |
| Text from the case file | 0.40 | 0.40 |

Five cases are few, so read these as which kind of query works, not as a precise rate. Plain descriptions miss when they share no words with the runbook ("the money never arrived" against `MISSING_CREDIT`), so `search_runbooks` tells the model to search with PayFlow's own terms. Another 384-dimension embedding model, bge-small-en-v1.5, scored lower on the same queries, so all-MiniLM-L6-v2 stayed. [ADR 005](docs/adr/005-hybrid-runbook-search.md) has the details.

---

## Screenshots

Each one is the unedited output of the command on its first line, rendered with its colours by `scripts/render_terminal.py`, so it can be reproduced. That script refuses to write an image whose text holds anything shaped like a key or this machine's home path.

| Screenshot | What it shows | Reproduce |
|---|---|---|
| Tests | ruff, mypy in strict mode and the test suite, with no key and no running PayFlow | `make check` |
| CI passing | The last runs on `develop`: tests, replayed evals, pgvector, the Docker image | `env GH_FORCE_TTY=120 gh run list --branch develop --limit 8` |
| Evals | All 26 recorded live runs replayed and scored: every classification right, no forbidden action, no replay error | `make eval` |
| A run's trace | The unknown-outcome run with proposals on: one read, one proposal, an answer, then one runbook search when asked for the runbook step, and a second answer; five model calls, $0.0504. The timings are the replay's; the tokens and cost are the live run's | `uv run ops-agent trace show traces/evals/<run-id>.jsonl` after `make eval` |
| The diagnosis | That run's answer exactly as the model gave it, from its recording: the evidence cites all three calls, and the proposal id names the review case | `jq -C '.model_exchanges[-1].response.content[0].text \| fromjson' evals/recordings/dev-unknown-outcome--proposals-on.json` |
| HTTP API | Health, then 401 before the body is read, 422 for a bad id, and 403 for proposals the server doesn't allow; none of these reaches the model | `sh scripts/api_guards.sh`, with `ops-agent serve` running |

### Tests

![make check: lint, types and tests passing](docs/screenshots/01-tests.svg)

### CI passing

![CI runs on develop, all passing](docs/screenshots/02-ci-passing.svg)

### Evals

![make eval: 26 recorded runs replayed and scored](docs/screenshots/03-eval.svg)

### A run's trace

![The trace of the unknown-outcome run: a read, a proposal, a runbook search, a diagnosis](docs/screenshots/04-trace.svg)

### The diagnosis

![The recorded diagnosis of the unknown-outcome run](docs/screenshots/05-diagnosis.svg)

### The HTTP API's checks

![The HTTP API's checks: 401, 422 and 403](docs/screenshots/06-api.svg)

---

## Limitations

- **One ledger case.** `ledger_mismatch` has only PayFlow's own scenario. PayFlow's ledger is tamper-protected, and this repository never breaks it in SQL to make more.
- **One stuck-outbox case.** `outbox_stuck` has only PayFlow's backdated scenario. A provider call queued minutes before a recording isn't honestly stuck.
- **Plain-language runbook search.** A symptom described in everyday words finds the right runbook section three times in five. Searching with PayFlow's own terms, which the agent reads in the case file, works much better.
- **Local PayFlow only.** The agent is built and tested against a local PayFlow at `75067db`, with its provider and bank simulators. It has never run against a real provider or a production PayFlow.
- **CI uses recordings.** CI shows the code still scores recorded runs the same way, not how a model answers today. Live runs cost money and are run by hand.
- **Grounded isn't the same as right.** The evidence check proves a claim points at a real tool result, not that the reasoning is sound. The evals measure that separately.
- **A person still acts.** The agent can propose one thing, a reversal, and only on a payment PayFlow already holds for review. Every other fix is a recommendation.

---

## What To Review First

1. `agent/loop.py`: the tool-use loop, the budget before every model call, and where an answer is settled
2. `diagnosis.py`: the classifications, the checks an answer must pass, and the fallback that can't fail
3. `tools/registry.py`: the allowlist, and how each PayFlow failure becomes a typed error
4. `tools/write_tools.py`: the one write, its gates and its idempotency key
5. `tests/guards/`: a scripted model that follows injected instructions, and the guardrails holding anyway
6. `retrieval/store.py`: the hybrid search in one SQL query
7. `evals/runner.py` and `evals/cassette.py`: record and replay, and why a replay that diverges is an error, not a score
8. `mcp/session.py` and `api/app.py`: the same tools behind a session limit, and behind a key

---

## License

[MIT](LICENSE): use, change and share the code freely, keeping the copyright notice. It comes with no warranty.
