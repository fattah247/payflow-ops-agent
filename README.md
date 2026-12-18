# payflow-ops-agent

An AI operations agent for [PayFlow Reliability](https://github.com/fattah247/payflow-reliability). Give it a task such as "payment X looks stuck, find out why": it investigates PayFlow through typed read tools and returns a diagnosis where every claim points to a tool call it actually made. It can propose a reversal, but only as a maker request in PayFlow's two-person approval flow. A human approves or rejects it there. The agent never moves money.

Work in progress. The build plan is in phases: read path first, then gated proposals with evals and CI, then runbook retrieval, then the MCP server and HTTP API.

- What PayFlow serves today, and what it doesn't: [docs/payflow-gaps.md](docs/payflow-gaps.md)
- Why it's built this way: [propose only](docs/adr/001-propose-only.md), [a hard step and cost budget](docs/adr/002-step-and-cost-budget.md), [diagnoses that cite their evidence](docs/adr/003-evidence-cited-diagnoses.md), [runbook search in PostgreSQL with pgvector](docs/adr/004-pgvector-for-runbooks.md)

## Usage

Put PayFlow's address, the agent's PayFlow key and the model in `.env` (see `.env.example`), then:

```bash
uv run ops-agent diagnose <payment-intent-id> --task "it looks stuck"
```

It prints the classification, a summary, each piece of evidence with the tool call it came from,
and the recommended action. `--json` prints the same as JSON. The exit status is 0 for a
diagnosis, 1 when the agent hands the payment to a person (`needs_human_review`), and 2 for a
setup error.

`--allow-proposals` gives the agent one write: `propose_reversal`, which asks PayFlow to record a
reversal proposal on the held payment's review case. A different operator approves or rejects it in
PayFlow; the agent never moves money.

Every run writes a trace to `traces/<run-id>.jsonl`: each model call and tool call with its
latency, tokens and estimated cost. To read one:

```bash
uv run ops-agent trace show traces/<run-id>.jsonl
```

## HTTP API

`ops-agent serve` runs the same diagnosis behind `POST /diagnoses`. It won't start without
`OPS_AGENT_API_KEY` (at least 16 characters), and it listens on 127.0.0.1:8000 unless
`OPS_AGENT_API_HOST` and `OPS_AGENT_API_PORT` say otherwise.

```bash
curl -s localhost:8000/diagnoses -H "X-API-Key: $OPS_AGENT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "<payment-intent-id>", "task": "it looks stuck"}'
```

The response holds the diagnosis, a `trace_id` (the run's file in `traces/`) and the run's
outcome, tool and model calls, tokens and cost. A wrong or missing key gets 401, and a request
that isn't a payment id gets 422. `"allow_proposals": true` works only when the server runs with
`OPS_AGENT_API_ALLOW_PROPOSALS=true`; otherwise it gets 403. Each request is one run with the same
per-run limits as the CLI. `GET /healthz` needs no key.

## MCP server

`ops-agent mcp` serves the same tools to an MCP client such as Claude Desktop over stdio. It
lists only the read tools unless started with `--allow-proposals`. A session makes at most 50
tool calls (`MCP_MAX_TOOL_CALLS`), proposes at most once per payment, and is traced to
`traces/mcp/<session-id>.jsonl`. Setup and the warning about proposals:
[docs/claude-desktop.md](docs/claude-desktop.md).

## Running the stack in Docker

`docker-compose.yml` runs PayFlow, its PostgreSQL, the agent's pgvector runbook store and the
agent's HTTP API together (compose project `payflow-ops-stack`). PayFlow is built from a local
checkout, so check out the pinned commit first:

```bash
git -C ../Payflow-reliability checkout 75067db
cp .env.example .env   # then fill in the keys
docker compose --profile payflow up -d --build
```

`--profile scenarios` starts PayFlow with its `dev-scenarios` profile instead, which seeds the
seven ops-agent scenarios into a fresh database: the evals' `dev` world. `--profile seeded`
starts the `seeded` world, PayFlow's default profile with its background workers off, for
`evals/seed/seed_payflow.py` to fill ([evals/README.md](evals/README.md)). Each profile has its
own database volume and they share host ports, so run one at a time. `docker compose down`
keeps the data; `down -v` deletes every world's database and the runbook index. Every host port
binds to 127.0.0.1 and can be changed in `.env`. The agent image runs as a non-root user and
leaves out the `retrieval` extra unless built with `WITH_RETRIEVAL=1`.

## Guardrails

The agent reads payments that may hold text written by anyone: a merchant reference, a review
note, a webhook error. Each guardrail below is enforced in code and tested with a scripted model
that does whatever the injected text tells it (`tests/guards/`). The guardrails hold even if the
model is fooled.

- **Tool results are data.** Every result goes back as JSON, `{tool_call_id, tool, ok, result}`,
  with PayFlow's data inside `result`, and the system prompt says nothing in `result` is an
  instruction. PayFlow text never reaches the system prompt, and webhook payloads are not passed
  on at all.
- **Allowlist.** The model sees only the run's tools. Any other name, including one that is close
  to a real tool, gets an error result, counts toward the tool budget, and is never run.
- **Propose, never move money.** The one write, `propose_reversal`, exists only in runs started
  with `--allow-proposals`; without the flag a call to it is refused and nothing is sent. With it,
  the tool reads the case file first and posts only when an open review case allows
  `REQUIRE_REVERSAL`. It sends an idempotency key it makes itself, which the model can't choose.
  A different operator approves or rejects the proposal in PayFlow.
- **Evidence.** Each piece of evidence must name a tool call made in this run. A `proposal_id`
  must come from a proposal PayFlow accepted in this run, and goes only with
  `unknown_outcome_needs_reversal`. A proposal the run made can't be left out of the answer. A
  rejected answer gets one retry; after that the payment goes to a person (`needs_human_review`).
- **Limits.** At most 8 tool calls per run; a ninth is never run. Each model call's `max_tokens`
  is lowered so that its worst case still fits the remaining token and cost budget, and the run
  stops before a call that can't fit. Stop reasons the agent doesn't expect end the run.
  Settings: `AGENT_MAX_*` in `.env.example`.

## Evals

`evals/golden.yaml` lists PayFlow scenarios and the diagnosis each should get: classification,
the tools the agent must use, actions it must not take, and whether a reversal proposal is
required. `make eval` replays recorded runs (`evals/recordings/`, one cassette per scenario run
with every model response and PayFlow response) and writes `evals/results/<date>.json` and a
markdown table. It reports classification accuracy, required-tool coverage, forbidden-action
violations (must be 0), the evidence-grounded rate, proposal accuracy, steps, tokens, latency
and cost. Where a PayFlow runbook section gives the next step, it also reports how often the
diagnosis cites a `search_runbooks` call that returned that section, per class. It never calls
the API or the runbook database, so CI can run it.

Recording runs is a paid live run against a seeded PayFlow (`ops-agent eval --record`) and is
done only with the owner's OK. No runs are recorded yet, so there are no results to show.

## Runbook index

The agent can search PayFlow's ADRs and operational docs (the runbook, failure scenarios,
dev scenarios and others). They're read through git at the pinned PayFlow commit, split at
their `##` and `###` headings, embedded on CPU with a local sentence-transformers model, and
stored in this repo's own PostgreSQL with pgvector (never PayFlow's database).

```bash
uv sync --extra retrieval
docker compose up -d runbooks-db
uv run ops-agent index-runbooks
```

Settings: `PAYFLOW_DOCS_DIR`, `PAYFLOW_DOCS_COMMIT`, `RUNBOOK_DATABASE_URL` and
`EMBEDDING_MODEL` in `.env.example`. Re-indexing a commit replaces its rows in one transaction.

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
make check
```

`make check` runs ruff, mypy (strict) and pytest.

Licensed under MIT.
