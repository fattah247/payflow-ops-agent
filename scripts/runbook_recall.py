"""Offline recall@5 of the golden runbook citations, for three styles of query.

For each golden scenario that names a runbook passage, search the indexed runbooks with:

- `alert`: the alert name of the expected runbook section, as an operator paged by it would type;
- `symptom`: one plain sentence describing what went wrong, without the alert's name;
- `case_file`: text taken mechanically from the scenario's recorded case file, which is what the
  agent reads first.

A query hits when one of its top k passages matches the scenario's `runbook_citation`. It needs
the `retrieval` extra and a runbook database indexed at the golden set's PayFlow commit; it never
calls the Anthropic API or PayFlow.

    uv run python scripts/runbook_recall.py [--k 5] [--json results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from payflow_ops_agent.evals.golden import GoldenSet, Scenario, load_golden
from payflow_ops_agent.retrieval.chunker import HEADING_SEPARATOR
from payflow_ops_agent.retrieval.search import Passage
from payflow_ops_agent.retrieval.setup import searcher_from_settings
from payflow_ops_agent.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "evals" / "golden.yaml"
CASE_FILES = ROOT / "tests" / "fixtures" / "payflow"
STYLES = ("alert", "symptom", "case_file")

# How an operator would describe each problem, written without the runbook's alert names.
SYMPTOMS: Mapping[str, str] = {
    "dev-missing-bank-line": (
        "The provider paid out the settlement, but the money never arrived in our bank account."
    ),
    "dev-unknown-outcome": (
        "A captured payment is on hold because the provider later said it failed, and it is"
        " waiting for an operator to decide what to do."
    ),
    "dev-missing-ledger": "A payment was captured, but there is no capture entry in the ledger.",
    "dev-failing-webhook": (
        "The merchant's server keeps rejecting our payment notifications, so they never heard"
        " that the payment succeeded."
    ),
    "dev-stuck-outbox": (
        "A refund request to the provider has been sitting pending for hours and nothing is"
        " sending it."
    ),
}


class Searcher(Protocol):
    def search(self, query: str, k: int) -> list[Passage]: ...


@dataclass(frozen=True)
class Result:
    scenario: str
    style: str
    query: str
    rank: int | None  # 1-based rank of the first matching passage in the top k, or None
    top: list[str]


def alert_query(scenario: Scenario) -> str:
    """The alert name of the first expected section, e.g. `PayflowLedgerInvariantViolated`."""
    citation = scenario.expect.runbook_citation
    assert citation is not None
    heading = citation.any_of[0].partition("#")[2]
    return heading.split(" (")[0].strip()


def case_file_query(case_file: Mapping[str, Any]) -> str:
    """What the case file says needs attention: state, waiting-on, unknown stages, open calls."""
    parts = [f"Payment {case_file['payment']['state']}."]
    waiting = case_file.get("attention", {}).get("waitingOn")
    if waiting:
        parts.append(f"Waiting on: {waiting}")
    for stage in case_file.get("certainty", []):
        if not stage.get("known"):
            parts.append(f"{stage['stage']} not known: {stage.get('evidence', '')}.")
    for case in case_file.get("reviewCases", []):
        parts.append(f"Review case {case.get('status')}: {case.get('reason')}.")
    for provider_call in case_file.get("providerCalls", []):
        if provider_call.get("status") != "SUCCEEDED":
            error = provider_call.get("lastError") or "no error recorded"
            parts.append(f"Provider call {provider_call.get('status')}: {error}.")
    return " ".join(parts)


def load_case_file(scenario_id: str) -> Mapping[str, Any]:
    path = CASE_FILES / scenario_id.replace("-", "_") / "case_file.json"
    body: Mapping[str, Any] = json.loads(path.read_text())["response"]["body"]
    return body


def queries(scenario: Scenario) -> dict[str, str]:
    return {
        "alert": alert_query(scenario),
        "symptom": SYMPTOMS[scenario.id],
        "case_file": case_file_query(load_case_file(scenario.id)),
    }


def score(scenario: Scenario, style: str, query: str, searcher: Searcher, k: int) -> Result:
    citation = scenario.expect.runbook_citation
    assert citation is not None
    passages = searcher.search(query, k)
    rank = next(
        (i for i, p in enumerate(passages, start=1) if citation.matches(p.path, p.heading_path)),
        None,
    )
    top = [
        f"{p.path}#{p.heading_path.split(HEADING_SEPARATOR)[-1].lstrip('#').strip()}"
        for p in passages
    ]
    return Result(scenario.id, style, query, rank, top)


def cited_scenarios(golden: GoldenSet) -> list[Scenario]:
    return [s for s in golden.scenarios if s.expect.runbook_citation is not None]


def run(golden: GoldenSet, searcher: Searcher, k: int) -> list[Result]:
    results = []
    for scenario in cited_scenarios(golden):
        for style, query in queries(scenario).items():
            results.append(score(scenario, style, query, searcher, k))
    return results


def recall(results: Sequence[Result], style: str) -> float:
    rows = [r for r in results if r.style == style]
    return sum(r.rank is not None for r in rows) / len(rows)


def render(results: Sequence[Result], k: int) -> str:
    lines = [
        f"| Scenario | {' | '.join(STYLES)} |",
        f"|---|{'---|' * len(STYLES)}",
    ]
    for scenario in dict.fromkeys(r.scenario for r in results):
        cells = []
        for style in STYLES:
            [row] = [r for r in results if r.scenario == scenario and r.style == style]
            cells.append(f"rank {row.rank}" if row.rank else "miss")
        lines.append(f"| {scenario} | {' | '.join(cells)} |")
    recalls = " | ".join(f"{recall(results, style):.2f}" for style in STYLES)
    lines.append(f"| **recall@{k}** | {recalls} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--json", type=Path, help="Also write every query, rank and top k here.")
    args = parser.parse_args(argv)
    settings = Settings()
    golden = load_golden(GOLDEN)
    if not settings.payflow_docs_commit.startswith(golden.payflow_commit[:7]):
        print("runbook_recall: PAYFLOW_DOCS_COMMIT is not the golden set's commit", file=sys.stderr)
        return 2
    searcher = searcher_from_settings(settings)
    if searcher is None:
        print(
            "runbook_recall: set RUNBOOK_DATABASE_URL and install the retrieval extra",
            file=sys.stderr,
        )
        return 2
    results = run(golden, searcher, args.k)
    print(render(results, args.k))
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
