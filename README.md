# payflow-ops-agent

An AI operations agent for [PayFlow Reliability](https://github.com/fattah247/payflow-reliability). Give it a task such as "payment X looks stuck, find out why": it investigates PayFlow through typed read tools and returns a diagnosis where every claim points to a tool call it actually made. It can propose a reversal, but only as a maker request in PayFlow's two-person approval flow. A human approves or rejects it there. The agent never moves money.

Work in progress. The build plan is in phases: read path first, then gated proposals with evals and CI, then runbook retrieval, then the MCP server and HTTP API.

- What PayFlow serves today, and what it doesn't: [docs/payflow-gaps.md](docs/payflow-gaps.md)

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

A run stops at 8 tool calls, a token budget and a cost budget (`AGENT_MAX_*` in `.env.example`).

## Evals

`evals/golden.yaml` lists PayFlow scenarios and the diagnosis each should get: classification,
the tools the agent must use, actions it must not take, and whether a reversal proposal is
required. `make eval` replays recorded runs (`evals/recordings/`, one cassette per scenario run
with every model response and PayFlow response) and writes `evals/results/<date>.json` and a
markdown table. It reports classification accuracy, required-tool coverage, forbidden-action
violations (must be 0), the evidence-grounded rate, proposal accuracy, steps, tokens, latency
and cost. It never calls the API, so CI can run it.

Recording runs is a paid live run against a seeded PayFlow (`ops-agent eval --record`) and is
done only with the owner's OK. No runs are recorded yet, so there are no results to show.

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
make check
```

`make check` runs ruff, mypy (strict) and pytest.

Licensed under MIT.
