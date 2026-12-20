# Smoke tests: every connection of a running stack

`make smoke` checks the whole system as it runs: both PayFlow worlds, the agent's API in its
container, the CLI, MCP over stdio and the runbook store. It needs no Anthropic key and spends
nothing. A scripted model (`fake_model.py`) answers the Messages API on this machine, so the real
SDK, agent loop and API run end to end without a request leaving it. Writes go only to the stack's
own throwaway databases.

Plain `pytest` and CI skip this folder; only `OPS_SMOKE=1` (set by `make smoke`) collects it.

## Bring up a stack to test

Two compose projects, one per eval world, on ports nothing else uses. Use a `.env` with
`PAYFLOW_API_KEY` (PayFlow's AGENT key), `OPS_AGENT_API_KEY`, `ANTHROPIC_API_KEY=smoke-dummy-not-a-key`,
`ANTHROPIC_BASE_URL=http://host.docker.internal:39999` (the scripted model on the host),
`ANTHROPIC_MODEL`, `PAYFLOW_DIR` (a PayFlow checkout at 75067db), and the simulator keys the
seeder needs:

```bash
PAYFLOW_PORT=38080 PAYFLOW_DB_PORT=35432 RUNBOOKS_DB_PORT=35433 OPS_AGENT_API_PORT=38000 \
  docker compose -p payflow-ops-e2e-dev --profile scenarios up -d --build --wait
PAYFLOW_PORT=48080 PAYFLOW_DB_PORT=45432 RUNBOOKS_DB_PORT=45433 OPS_AGENT_API_PORT=48000 \
  docker compose -p payflow-ops-e2e-seeded --profile seeded up -d --build --wait
PAYFLOW_BASE_URL=http://localhost:48080 python3 evals/seed/seed_payflow.py seeded
```

## Run

```bash
SMOKE_AGENT_KEY=<PayFlow AGENT key> SMOKE_API_KEY=<OPS_AGENT_API_KEY> \
SMOKE_CONTAINERS="payflow-ops-e2e-dev-agent-api-1 payflow-ops-e2e-seeded-agent-api-1" \
  make smoke
```

| Setting | Default |
|---|---|
| `SMOKE_DEV_PAYFLOW`, `SMOKE_SEEDED_PAYFLOW` | `http://localhost:38080`, `http://localhost:48080` |
| `SMOKE_DEV_API` | `http://localhost:38000` |
| `SMOKE_RUNBOOK_DB` | `postgresql://ops_agent:ops_agent@localhost:35433/ops_agent` |
| `SMOKE_PAYFLOW_DOCS_DIR` | `../Payflow-reliability` (indexed at 75067db through git) |
| `SMOKE_FAKE_MODEL_PORT` | `39999` (must match the stack's `ANTHROPIC_BASE_URL`) |
| `SMOKE_CONTAINERS` | agent containers whose traces are scanned for secrets |

The runbook check needs the `retrieval` extra (`uv sync --extra retrieval`). The propose check
leaves a reversal proposal in the `dev` world's database, and a second run accepts it.

## What it checks

1. PayFlow in both worlds and the agent API are up.
2. Every read tool for all 23 golden lookups, parsed with no schema errors, and a 403 outside the
   AGENT allow-list.
3. `propose_reversal` against live PayFlow: proposed or already proposed, the replay, 409, 422,
   404, not eligible on a healthy payment, and refused without proposals on.
4. `index-runbooks` at 75067db, and a search finds every golden `runbook_citation` passage.
5. MCP over stdio: tool lists with and without `--allow-proposals`, every read tool, the session
   limit, and the trace.
6. The API in its container: 401 before the body, 403, 422, no key or traceback in errors, and a
   diagnosis end to end.
7. The CLI end to end with its trace, and exit 2 without a model key.
8. Faults: PayFlow down or refusing the key (no `healthy` may stand), PayFlow slow (timeouts with backoff), the runbook DB down
   (`unavailable`), and a wrong PayFlow key.
9. Concurrent diagnoses and tool calls.
10. Every trace written above, and the containers' traces, hold no key.
