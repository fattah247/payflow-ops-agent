"""scripts/runbook_recall.py without a database or model: queries, ranks and the table."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.retrieval.chunker import HEADING_SEPARATOR
from payflow_ops_agent.retrieval.search import Passage

SCRIPT = Path(__file__).parents[2] / "scripts" / "runbook_recall.py"


@pytest.fixture
def recall(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("runbook_recall_under_test", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look the module up by name while it loads.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def passage(path: str, *headings: str) -> Passage:
    return Passage(path, HEADING_SEPARATOR.join(headings), "text", "75067db", 0.5)


class FixedSearcher:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[Passage]:
        self.queries.append((query, k))
        return self.passages[:k]


def test_every_cited_scenario_has_all_three_queries(recall: ModuleType) -> None:
    golden = load_golden(recall.GOLDEN)
    cited = recall.cited_scenarios(golden)
    assert {s.id for s in cited} == set(recall.SYMPTOMS)
    for scenario in cited:
        built = recall.queries(scenario)
        assert set(built) == set(recall.STYLES)
        assert all(text.strip() for text in built.values())


def test_the_alert_query_is_the_sections_alert_name(recall: ModuleType) -> None:
    golden = load_golden(recall.GOLDEN)
    [ledger] = [s for s in golden.scenarios if s.id == "dev-missing-ledger"]
    assert recall.alert_query(ledger) == "PayflowLedgerInvariantViolated"


def test_the_case_file_query_says_what_needs_attention(recall: ModuleType) -> None:
    text = recall.case_file_query(recall.load_case_file("dev-missing-ledger"))
    assert text.startswith("Payment SUCCESS.")
    assert "CAPTURED not known: no capture journal." in text


def test_rank_is_the_first_matching_passage(recall: ModuleType) -> None:
    golden = load_golden(recall.GOLDEN)
    [ledger] = [s for s in golden.scenarios if s.id == "dev-missing-ledger"]
    searcher = FixedSearcher(
        [
            passage("docs/runbook.md", "# Runbook", "## PayflowPaymentsStuck (ticket)"),
            passage("docs/runbook.md", "# Runbook", "## PayflowLedgerInvariantViolated (page)"),
        ]
    )
    result = recall.score(ledger, "symptom", "a query", searcher, 5)
    assert result.rank == 2
    assert result.top[1] == "docs/runbook.md#PayflowLedgerInvariantViolated (page)"
    assert searcher.queries == [("a query", 5)]
    assert recall.score(ledger, "symptom", "q", FixedSearcher([]), 5).rank is None


def test_the_table_reports_recall_per_style(recall: ModuleType) -> None:
    golden = load_golden(recall.GOLDEN)
    results = recall.run(golden, FixedSearcher([]), 5)
    assert len(results) == 3 * len(recall.SYMPTOMS)
    assert all(r.rank is None for r in results)
    table = recall.render(results, 5)
    assert table.splitlines()[-1] == "| **recall@5** | 0.00 | 0.00 | 0.00 |"
