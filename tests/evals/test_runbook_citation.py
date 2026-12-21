"""runbook_citation counts when the diagnosis cites a search that returned a named passage."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from payflow_ops_agent.evals.cassette import Cassette, ModelExchange
from payflow_ops_agent.evals.golden import RunbookCitation, load_golden
from payflow_ops_agent.evals.report import render_markdown
from payflow_ops_agent.evals.runner import planned_runs, replay_all, replay_run

from .scripted_runs import GOLDEN, load_cassette, record_test_cassettes, runbook_searcher

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


def test_citation_entries_name_a_file_or_a_section() -> None:
    citation = RunbookCitation(
        any_of=("docs/runbook.md#PayflowApprovalWaiting (ticket)", "docs/adr/018.md")
    )
    assert citation.matches("docs/runbook.md", "# Runbook › ## PayflowApprovalWaiting (ticket)")
    assert citation.matches("docs/adr/018.md", "# 018 Two-Person Approval › ## Decision")
    assert not citation.matches(
        "docs/runbook.md", "# Runbook › ## PayflowReviewQueueAging (ticket)"
    )
    assert not citation.matches("docs/other.md", "# Runbook › ## PayflowApprovalWaiting (ticket)")


@pytest.mark.parametrize("entry", ["docs/runbook.txt", "docs/runbook.md#", "#Heading only"])
def test_bad_citation_entries_are_rejected(entry: str) -> None:
    with pytest.raises(ValidationError):
        RunbookCitation(any_of=(entry,))


def test_a_citation_needs_search_runbooks_required() -> None:
    golden = load_golden(GOLDEN)
    reversal = next(s for s in golden.scenarios if s.id == "dev-missing-ledger")
    raw = reversal.expect.model_dump()
    raw["required_tools"] = [t for t in raw["required_tools"] if t != "search_runbooks"]
    with pytest.raises(ValidationError, match="needs search_runbooks in required_tools"):
        type(reversal.expect).model_validate(raw)


def test_cassettes_carry_the_search_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    ledger = next(r for r in planned_runs(golden) if r.scenario.id == "dev-missing-ledger")
    cassette = load_cassette(cassettes, ledger)
    assert cassette.runbook_commit == "75067db"
    [search] = cassette.runbook_searches
    assert (search.query, search.k) == ("PayflowLedgerInvariantViolated (page)", 8)
    assert any(
        p.heading_path.endswith("PayflowLedgerInvariantViolated (page)") for p in search.passages
    )


def test_cited_runbook_passages_are_counted_per_class(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    report = replay_all(golden, cassettes, tmp_path / "replay", now=lambda: NOW)
    summary = report.summary
    assert summary.runbook_citation_rate == 1.0
    per_class = summary.runbook_citation_per_class
    assert (
        per_class["unknown_outcome_needs_reversal"].cases,
        per_class["unknown_outcome_needs_reversal"].correct,
    ) == (2, 2)
    assert sum(score.cases for score in per_class.values()) == 6
    assert "healthy" not in per_class
    markdown = render_markdown(report)
    assert "| Runbook-citation rate | 100% of 6 runs |" in markdown
    assert "| ledger_mismatch | 1 | 1 | 100% |" in markdown


def test_a_search_that_returned_other_passages_is_not_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    unrelated = runbook_searcher(headings=("PayflowMetricsStale (ticket)",))
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec", searcher=unrelated)
    report = replay_all(golden, cassettes, tmp_path / "replay", now=lambda: NOW)
    assert report.summary.runbook_citation_rate == 0.0
    assert report.summary.accuracy == 1.0


def test_a_search_the_diagnosis_does_not_cite_is_not_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = next(r for r in planned_runs(golden) if r.scenario.id == "dev-stuck-outbox")
    cassette = load_cassette(cassettes, run)
    final = cassette.model_exchanges[-1]
    message = json.loads(json.dumps(final.response))
    answer_json = json.loads(message["content"][0]["text"])
    answer_json["evidence"] = [e for e in answer_json["evidence"] if e["tool_call_id"] != "toolu_4"]
    message["content"][0]["text"] = json.dumps(answer_json)
    edited = cassette.model_copy(
        update={
            "model_exchanges": [
                *cassette.model_exchanges[:-1],
                ModelExchange(messages=final.messages, response=message),
            ],
            # As if recorded before the runbook-step retry: that run answered without asking again.
            "runbook_step_retry": False,
        }
    )
    score = replay_run(run, edited, tmp_path / "replay")
    assert score.status == "scored"
    assert score.runbook_citation_expected
    assert not score.runbook_cited


def test_an_unrecorded_search_is_a_replay_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cassettes = tmp_path / "recordings"
    golden = record_test_cassettes(monkeypatch, cassettes, tmp_path / "rec")
    run = next(r for r in planned_runs(golden) if r.scenario.id == "dev-stuck-outbox")
    cassette: Cassette = load_cassette(cassettes, run)
    [search] = cassette.runbook_searches
    other_query = cassette.model_copy(
        update={"runbook_searches": [search.model_copy(update={"query": "something else"})]}
    )
    score = replay_run(run, other_query, tmp_path / "replay")
    assert score.status == "replay_error"
    assert "search_runbooks('PayflowProviderCallsBacklogAging (page)', k=8) was not recorded" in (
        score.error or ""
    )
