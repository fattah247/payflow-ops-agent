"""Test cassettes: a scripted model over the recorded dev scenarios, through the real recorder.

These are test data for the eval runner, never results: the model's answers are written here.
"""

import atexit
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from payflow_ops_agent.evals.cassette import Cassette
from payflow_ops_agent.evals.golden import GoldenSet, load_golden
from payflow_ops_agent.evals.runner import PlannedRun, planned_runs, record_run
from payflow_ops_agent.retrieval.chunker import chunk_markdown
from payflow_ops_agent.retrieval.search import RunbookSearcher, Searcher
from payflow_ops_agent.settings import Settings

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_use
from ..retrieval.fakes import FakeEmbedder, MemoryStore
from ..tools.fake_payflow import RECORDED, recorded, scenario

REPO = Path(__file__).parent.parent.parent
REAL_GOLDEN = REPO / "evals" / "golden.yaml"


def _dev_world_golden() -> Path:
    """The golden set's dev world only: scripted runs replay PayFlow's dev-scenario recordings."""
    data = yaml.safe_load(REAL_GOLDEN.read_text(encoding="utf-8"))
    data["scenarios"] = [entry for entry in data["scenarios"] if entry["world"] == "dev"]
    folder = Path(tempfile.mkdtemp(prefix="golden-dev-world-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    path = folder / "golden.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


GOLDEN = _dev_world_golden()

# For each golden scenario: the fixture folder, and the tool the scripted model reads after the
# case file (None: the case file is enough).
SCRIPT: dict[str, tuple[str, str | None]] = {
    "dev-healthy-settled": ("dev_healthy_settled", None),
    "dev-missing-bank-line": ("dev_missing_bank_line", "get_reconciliation_status"),
    "dev-duplicate-retry": ("dev_duplicate_retry", None),
    "dev-unknown-outcome": ("dev_unknown_outcome", None),
    "dev-missing-ledger": ("dev_missing_ledger", "get_ledger_entries"),
    "dev-failing-webhook": ("dev_failing_webhook", "get_webhook_deliveries"),
    "dev-stuck-outbox": ("dev_stuck_outbox", "get_outbox_events"),
}
ACCEPTED = recorded("agent", "reversal_request_accepted")["response"]["body"]

# Test-only runbook sections under PayFlow's real runbook headings (75067db), so the scripted
# model's searches return passages the golden set's runbook_citation entries can match.
RUNBOOK_HEADINGS = (
    "PayflowLedgerInvariantViolated (page)",
    "PayflowProviderCallsBacklogAging (page)",
    "PayflowReconciliationBreaksOverdue (page)",
    "PayflowReviewQueueAging (ticket)",
    "PayflowApprovalWaiting (ticket)",
    "PayflowMerchantWebhooksFailing (ticket)",
)
DOCS_COMMIT = "75067dbc4dc1000000000000000000000000test"


def runbook_searcher(headings: tuple[str, ...] = RUNBOOK_HEADINGS) -> RunbookSearcher:
    markdown = "# Runbook\n\n" + "".join(f"## {h}\n\nDo. Test step for {h}.\n\n" for h in headings)
    chunks = chunk_markdown(markdown, path="docs/runbook.md", commit=DOCS_COMMIT)
    embedder, store = FakeEmbedder(), MemoryStore()
    store.replace_commit(DOCS_COMMIT, chunks, embedder.embed([c.embedding_input() for c in chunks]))
    return RunbookSearcher(embedder, store, DOCS_COMMIT[:7])


class RecordedPayFlow:
    """Serves one scenario's recorded responses by method, path and query (paging ignored)."""

    def __init__(self, folder: str, payment: str) -> None:
        self.routes: dict[str, tuple[int, Any]] = {}
        for path in sorted((RECORDED / folder).glob("*.json")):
            envelope = json.loads(path.read_text())
            request = envelope["request"]
            key = self.key(request["method"], request["path"], request["query"])
            self.routes.setdefault(
                key, (envelope["response"]["status"], envelope["response"]["body"])
            )
        reversal = f"/api/payment-intents/{payment}/reversal-requests"
        self.routes[self.key("POST", reversal, {})] = (202, ACCEPTED)

    @staticmethod
    def key(method: str, path: str, query: dict[str, Any]) -> str:
        kept = sorted((k, str(v)) for k, v in query.items() if k not in ("limit", "after"))
        return json.dumps([method, path, kept])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        key = self.key(request.method, request.url.path, dict(request.url.params))
        if key not in self.routes:
            return httpx.Response(404, json={"status": 404, "code": "ROUTE_NOT_FOUND"})
        status, body = self.routes[key]
        return httpx.Response(status, json=body)


def scripted_model(
    run: PlannedRun, payment: str, *, classification: str | None = None
) -> ScriptedModel:
    """A model that reads what the scenario needs and gives the golden answer."""
    expect = run.scenario.expectation_for(run.allow_proposals)
    _, second = SCRIPT[run.scenario.id]
    steps = [calls(tool_use("toolu_1", "get_transaction", transaction_id=payment))]
    cited = ["toolu_1"]
    if second is not None:
        steps.append(calls(tool_use("toolu_2", second, transaction_id=payment)))
        cited = ["toolu_2"]
    if expect.runbook_citation is not None:
        query = expect.runbook_citation.any_of[0].partition("#")[2]
        steps.append(calls(tool_use("toolu_4", "search_runbooks", query=query, k=8)))
        cited.append("toolu_4")
    proposal_id = None
    if expect.proposal == "required":
        reason = "The provider contradicted the capture; reverse the payment."
        steps.append(
            calls(tool_use("toolu_3", "propose_reversal", transaction_id=payment, reason=reason))
        )
        proposal_id = ACCEPTED["id"]
    steps.append(
        answer(
            {
                "transaction_id": payment,
                "classification": classification or expect.classification.value,
                "summary": "Scripted test answer.",
                "evidence": [{"tool_call_id": c, "finding": "test"} for c in cited],
                "recommended_action": "Test only.",
                "proposal_id": proposal_id,
                "confidence": 0.9,
            }
        )
    )
    return ScriptedModel(*steps)


def record_test_cassettes(
    monkeypatch: pytest.MonkeyPatch,
    cassettes: Path,
    trace_dir: Path,
    *,
    wrong: dict[str, str] | None = None,
    searcher: Searcher | None = None,
) -> GoldenSet:
    """Record every planned run of the golden set; `wrong` maps a scenario to a bad class."""
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("PAYFLOW_API_KEY", "test-key-never-sent")
    settings = Settings(_env_file=None)
    golden = load_golden(GOLDEN)
    for run in planned_runs(golden):
        folder, _ = SCRIPT[run.scenario.id]
        payment: str = scenario(folder)["paymentIntentId"]
        model = scripted_model(run, payment, classification=(wrong or {}).get(run.scenario.id))
        transport = httpx.MockTransport(RecordedPayFlow(folder, payment))
        record_run(
            run,
            golden,
            settings,
            cassettes,
            trace_dir,
            model=model,
            transport=transport,
            searcher=searcher or runbook_searcher(),
        )
    return golden


def load_cassette(cassettes: Path, run: PlannedRun) -> Cassette:
    return Cassette.load(cassettes / run.cassette)
