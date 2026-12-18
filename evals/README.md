# Evals

- `golden.yaml`: every scenario and the diagnosis it should get (shape in the loader,
  `src/payflow_ops_agent/evals/golden.py`).
- `seed/seed_payflow.py`: seeds a local PayFlow for the evals and writes `scenarios.json`.

## Seeding PayFlow

Start PayFlow on an empty database with its `dev-scenarios` profile (PayFlow's
`docs/dev-scenarios.md`): it seeds its seven scenarios and turns its background workers off. Then:

```bash
PAYFLOW_COMMIT=<payflow sha> python3 evals/seed/seed_payflow.py
```

The seeder adds its own cases through PayFlow's API and simulators, one merchant each (`seed-*`,
reference `SEED-*-1`), and refuses a database it has seeded before. `scenarios.json` lists every
case with its lookup, expected class and proposal, and the payment ids of that seed for reference
only: evals find payments by merchant and reference, never by id.

## Coverage limits

- **Missing ledger entry** (`ledger_mismatch`): one case only, PayFlow's `dev-missing-ledger`.
  PayFlow can't lose a journal through its API; its own seeder deletes one in SQL. We never break
  the ledger in SQL ourselves.
- **Stuck outbox call** (`outbox_stuck`): one case only, PayFlow's `dev-stuck-outbox`, backdated
  two hours with an expired lease. A refund queued minutes before a run isn't honestly stuck.
