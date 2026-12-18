# payflow-ops-agent

An AI operations agent for [PayFlow Reliability](https://github.com/fattah247/payflow-reliability). Give it a task such as "payment X looks stuck, find out why": it investigates PayFlow through typed read tools and returns a diagnosis where every claim points to a tool call it actually made. It can propose a reversal, but only as a maker request in PayFlow's two-person approval flow. A human approves or rejects it there. The agent never moves money.

Work in progress. The build plan is in phases: read path first, then gated proposals with evals and CI, then runbook retrieval, then the MCP server and HTTP API.

- What PayFlow serves today, and what it doesn't: [docs/payflow-gaps.md](docs/payflow-gaps.md)

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
make check
```

`make check` runs ruff, mypy (strict) and pytest.

Licensed under MIT.
