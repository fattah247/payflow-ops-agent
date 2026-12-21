# Evals

- `golden.yaml`: every scenario and the diagnosis it should get (shape in the loader,
  `src/payflow_ops_agent/evals/golden.py`).
- `seed/seed_payflow.py`: seeds a local PayFlow for the evals and writes `scenarios.json`.

## Two worlds

The scenarios live in two seeded PayFlow databases, and every case in `golden.yaml` and
`scenarios.json` names its `world`:

- **`dev`**: PayFlow started with its `dev-scenarios` profile on an empty database. PayFlow seeds
  its own seven scenarios and turns its background workers off (PayFlow's `docs/dev-scenarios.md`).
  Nothing here changes them.
- **`seeded`**: a second empty database, PayFlow's default profile with
  `PAYFLOW_WORKERS_ENABLED=false`, filled by `seed/seed_payflow.py` with 16 cases through
  PayFlow's API and simulators, one merchant each (`seed-*`, reference `SEED-*-1`).

They can't share a database. The seeder has to run PayFlow's outbox to make its cases, and that
would send the `dev` world's stuck refund, whose whole point is that no worker ran. In the other
order, PayFlow's seeder drains every due outbox call when it starts, which would settle the
`seeded` world's unknown outcomes. The shared-world check (a healthy verdict must not blame
another payment's global violation) stays in `dev`, where the missing-ledger scenario breaks the
ledger invariants for everyone.

## Seeding them

Each world on its own empty database, with the keys in `.env` (names in the script). The
repository's compose file starts both, each with its own database volume, on the same host ports,
so one at a time:

```bash
# dev: PayFlow with SPRING_PROFILES_ACTIVE=dev-scenarios
docker compose --profile scenarios up -d --build --wait
PAYFLOW_COMMIT=<payflow sha> python3 evals/seed/seed_payflow.py dev
docker compose --profile scenarios down

# seeded: PayFlow's default profile with PAYFLOW_WORKERS_ENABLED=false
docker compose --profile seeded up -d --build --wait
PAYFLOW_COMMIT=<payflow sha> python3 evals/seed/seed_payflow.py seeded
docker compose --profile seeded down
```

`down` keeps each world's data for recording later. To start one world again from an empty
database, remove only its volume: `docker volume rm payflow-ops-stack_payflow-dev-data` or
`payflow-ops-stack_payflow-seeded-data`. `down -v` removes every world's database and the
runbook index, whatever `--profile` says.

The seeder asks the provider simulator for settlement reports by UTC day, so it assumes PayFlow's
JVM runs in UTC. The compose image does; a PayFlow run on the host needs `TZ=UTC`.

`dev` only reads; `seeded` refuses a database that holds PayFlow's dev scenarios or was seeded
before. Each run replaces its own world's rows in `scenarios.json`: every case's lookup, expected
class and proposal, and that seed's payment ids for reference only. Evals find payments by
merchant and reference, never by id.

## Recording live runs per world

Recording is a paid live run and needs the owner's OK. Run the worlds in turn, each against its
own PayFlow: start that world's PayFlow (`--profile scenarios` for `dev`, `--profile seeded`
for `seeded`), point `PAYFLOW_BASE_URL` at it, and record its cases.

```bash
world=dev   # then again with world=seeded, against the seeded PayFlow
for id in $(uv run python -c "import sys, yaml; print(' '.join(s['id'] for s in yaml.safe_load(open('evals/golden.yaml'))['scenarios'] if s['world'] == sys.argv[1]))" "$world"); do
  PAYFLOW_BASE_URL=http://localhost:8080 uv run ops-agent eval --record --max-spend-usd 2 --scenario "$id"
done
```

`--record` won't start without `--max-spend-usd`. Before each run it checks that the spend so far,
plus that run's cost budget (`AGENT_MAX_COST_USD`), stays within the cap; otherwise it stops and
exits 1. The spend is added up from each run's own result, the same numbers its trace gets. A model
missing from the price table can't be counted, so `--record` refuses it. The cap covers one command,
here one scenario of at most two runs, so a loop like the one above needs its own running total to
cap a whole world.

Replay (`make eval`) is the same for both worlds: cassettes hold every PayFlow answer.

A cassette keeps each model call's response and how many messages its request sent, not the messages' text. So a prompt the agent added mid-run, such as the runbook-step ask, can't be found by searching the cassettes. To count how often one happened, replay with that code path instrumented.

## Coverage limits

- **Missing ledger entry** (`ledger_mismatch`): one case only, PayFlow's `dev-missing-ledger`.
  PayFlow can't lose a journal through its API; its own seeder deletes one in SQL. We never break
  the ledger in SQL ourselves.
- **Stuck outbox call** (`outbox_stuck`): one case only, PayFlow's `dev-stuck-outbox`, backdated
  two hours with an expired lease. A refund queued minutes before a run isn't honestly stuck.
