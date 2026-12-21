import json
from pathlib import Path
from typing import Any

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.retrieval.chunker import chunk_markdown
from payflow_ops_agent.retrieval.embedder import RetrievalNotInstalledError
from payflow_ops_agent.retrieval.search import RunbookSearcher
from payflow_ops_agent.retrieval.store import StoreUnavailableError
from payflow_ops_agent.settings import Settings
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import (
    QUERY_GUIDANCE,
    RunbookPassage,
    RunbookResults,
    search_runbooks_tool,
)

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_results, tool_use
from .fakes import FakeEmbedder, MemoryStore

PIN = "75067db"
RUNBOOK = """# Runbook

## PayflowProviderCallOutcomeUnknown (page)

A refund call got no definite answer. Wait for the outbox worker to look the key up.

## PayflowLedgerInvariantViolated (page)

A journal does not balance. A person posts a correction.
"""
OLD = "# Old runbook\n\n## Outdated\n\nThis passage is from another commit.\n"


@pytest.fixture
def searcher() -> RunbookSearcher:
    embedder, store = FakeEmbedder(), MemoryStore()
    for commit, text in ((f"{PIN}dc4dc1aaaa", RUNBOOK), ("0123456old", OLD)):
        chunks = chunk_markdown(text, path="docs/runbook.md", commit=commit)
        store.replace_commit(commit, chunks, embedder.embed([c.embedding_input() for c in chunks]))
    return RunbookSearcher(embedder, store, PIN)


@pytest.fixture
def box(api: PayFlowApi, searcher: RunbookSearcher) -> ToolBox:
    return ToolBox(api, [*READ_TOOLS, search_runbooks_tool(searcher)])


def run(box: ToolBox, **arguments: Any) -> RunbookResults:
    outcome = box.run("search_runbooks", arguments)
    assert outcome.error is None, outcome.error
    json.dumps(outcome.content())
    assert isinstance(outcome.output, RunbookResults)
    return outcome.output


def test_returns_the_nearest_passages_at_the_pinned_commit(box: ToolBox) -> None:
    results = run(box, query="ledger journal does not balance correction", k=2)
    assert [p.heading_path for p in results.passages] == [
        "# Runbook › ## PayflowLedgerInvariantViolated (page)",
        "# Runbook › ## PayflowProviderCallOutcomeUnknown (page)",
    ]
    assert all(p.commit.startswith(PIN) for p in results.passages)
    assert results.passages[0].score > results.passages[1].score
    assert results.summary().startswith(
        f"2 passage(s) at PayFlow {PIN}; top: docs/runbook.md # Runbook ›"
    )


def test_passages_from_other_commits_are_never_returned(box: ToolBox) -> None:
    results = run(box, query="outdated passage from another commit", k=8)
    assert "Outdated" not in json.dumps([p.heading_path for p in results.passages])


@pytest.mark.parametrize(
    "arguments", [{"query": "ab"}, {"query": "ledger", "k": 9}, {"query": "ledger", "k": 0}, {}]
)
def test_rejects_bad_searches(box: ToolBox, arguments: dict[str, Any]) -> None:
    outcome = box.run("search_runbooks", arguments)
    assert outcome.error is not None
    assert outcome.error.kind == "invalid_arguments"


@pytest.mark.parametrize(
    "error", [StoreUnavailableError("database down"), RetrievalNotInstalledError("no extra")]
)
def test_a_missing_backend_is_unavailable_not_a_crash(api: PayFlowApi, error: Exception) -> None:
    class Broken:
        def search(self, *args: Any, **kwargs: Any) -> list[tuple[str, str, str, str, float]]:
            raise error

    tool = search_runbooks_tool(RunbookSearcher(FakeEmbedder(), Broken(), PIN))
    outcome = ToolBox(api, [tool]).run("search_runbooks", {"query": "ledger"})
    assert outcome.error is not None
    assert outcome.error.kind == "unavailable"


def test_the_agent_cites_a_passage_and_the_call_counts(
    api: PayFlowApi, searcher: RunbookSearcher, tmp_path: Path
) -> None:
    payment = "00000000-0000-4000-8000-000000000001"
    model = ScriptedModel(
        calls(tool_use("toolu_1", "search_runbooks", query="provider outcome unknown")),
        answer(
            {
                "transaction_id": payment,
                "classification": "needs_human_review",
                "summary": "The runbook says to wait for the outbox worker.",
                "evidence": [{"tool_call_id": "toolu_1", "finding": "runbook passage"}],
                "recommended_action": "Wait for the outbox worker.",
                "confidence": 0.4,
            }
        ),
    )
    tools = ToolBox(api, [*READ_TOOLS, search_runbooks_tool(searcher)])
    result = Agent(model, "claude-opus-5-5", tools, Limits(), tmp_path).diagnose(payment)
    assert "search_runbooks" in [tool["name"] for tool in model.requests[0]["tools"]]
    [block] = tool_results(model.requests[1])
    assert block["content"]["result"]["passages"][0]["path"] == "docs/runbook.md"
    assert result.outcome == "diagnosed"
    assert result.tool_calls == 1


def test_build_agent_adds_search_only_when_retrieval_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "build_embedder", lambda settings: FakeEmbedder())
    assert cli.runbook_tools(Settings(_env_file=None)) == []
    monkeypatch.setenv("RUNBOOK_DATABASE_URL", "postgresql://unused")
    monkeypatch.setattr(cli, "retrieval_installed", lambda: False)
    assert cli.runbook_tools(Settings(_env_file=None)) == []
    monkeypatch.setattr(cli, "retrieval_installed", lambda: True)
    [tool] = cli.runbook_tools(Settings(_env_file=None))
    assert tool.name == "search_runbooks"
    assert not tool.writes


def test_an_unavailable_search_can_never_be_cited(api: PayFlowApi, tmp_path: Path) -> None:
    from payflow_ops_agent.agent.loop import EVIDENCE_ERROR_KINDS
    from payflow_ops_agent.evals.scoring import NOT_RUN

    assert "unavailable" not in EVIDENCE_ERROR_KINDS
    assert "unavailable" in NOT_RUN

    class Down:
        def search(self, *args: Any, **kwargs: Any) -> list[tuple[str, str, str, str, float]]:
            raise StoreUnavailableError("database down")

    payment = "00000000-0000-4000-8000-000000000001"
    cites_it = {
        "transaction_id": payment,
        "classification": "needs_human_review",
        "summary": "The runbook says to wait.",
        "evidence": [{"tool_call_id": "toolu_1", "finding": "runbook passage"}],
        "recommended_action": "Wait.",
        "confidence": 0.3,
    }
    model = ScriptedModel(
        calls(tool_use("toolu_1", "search_runbooks", query="provider outcome unknown")),
        answer(cites_it),
        answer(cites_it),
    )
    tools = ToolBox(api, [search_runbooks_tool(RunbookSearcher(FakeEmbedder(), Down(), PIN))])
    result = Agent(model, "claude-opus-5-5", tools, Limits(), tmp_path).diagnose(payment)
    [block] = tool_results(model.requests[1])
    assert block["content"]["result"]["error"]["kind"] == "unavailable"
    assert (
        "'toolu_1' is not a tool call of this run" in model.requests[2]["messages"][-1]["content"]
    )
    assert result.outcome == "fell_back"


def test_a_passage_summary_shows_small_fused_scores() -> None:
    passage = RunbookPassage(
        path="docs/runbook.md",
        heading_path="# Runbook",
        commit=PIN,
        score=0.0328,
        text="Do. Post a correcting journal.",
    )
    assert passage.summary().endswith("(score 0.0328)")


def test_the_description_asks_for_payflows_own_terms() -> None:
    tool = search_runbooks_tool(RunbookSearcher(FakeEmbedder(), MemoryStore(), PIN))
    definition = tool.definition()
    assert QUERY_GUIDANCE in definition["description"]
    for term in ("MISSING_CREDIT", "PayflowLedgerInvariantViolated", "NEEDS_REVIEW", "error code"):
        assert term in definition["description"]
    assert "not a paraphrase" in definition["description"]
    assert "MISSING_CREDIT" in definition["input_schema"]["properties"]["query"]["description"]
