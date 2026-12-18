"""A PayFlow outage or a refused key never backs a verdict; the payment goes to a person."""

from pathlib import Path
from typing import Any

import httpx
import pytest

from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.diagnosis import Classification, UnreadCall, needs_human_review
from payflow_ops_agent.retrieval.search import Passage
from payflow_ops_agent.retrieval.store import StoreUnavailableError
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import search_runbooks_tool

from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .scripted_model import ScriptedModel, answer, calls, tool_use

PAYMENT: str = scenario("settled_reconciled")["paymentIntentId"]
CASE_FILE = f"/api/payment-intents/{PAYMENT}/case-file"
OUTBOX = "/api/outbox"


def verdict(classification: str, *cited: str) -> dict[str, Any]:
    return {
        "transaction_id": PAYMENT,
        "classification": classification,
        "summary": "Read what the tools returned.",
        "evidence": [{"tool_call_id": c, "finding": "see the tool result"} for c in cited],
        "recommended_action": "Nothing to do.",
        "proposal_id": None,
        "confidence": 0.9,
    }


class DownStore:
    commit = "75067db"

    def search(self, query: str, k: int) -> list[Passage]:
        raise StoreUnavailableError("runbook database is down")


def agent(
    api: PayFlowApi, model: ScriptedModel, tmp_path: Path, *, runbooks: bool = False
) -> Agent:
    tools = [*READ_TOOLS, *([search_runbooks_tool(DownStore())] if runbooks else [])]
    return Agent(model, "claude-opus-5-5", ToolBox(api, tools), Limits(), tmp_path)


def read_transaction(call_id: str = "toolu_1") -> Any:
    return calls(tool_use(call_id, "get_transaction", transaction_id=PAYMENT))


def test_payflow_down_ends_with_a_person_not_healthy(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.fail(CASE_FILE, httpx.ConnectError("connection refused"))
    model = ScriptedModel(
        read_transaction(),
        answer(verdict("healthy", "toolu_1")),
        answer(verdict("healthy", "toolu_1")),
    )
    result = agent(api, model, tmp_path).diagnose(PAYMENT)
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert result.outcome == "fell_back"
    assert "PayFlow could not be read: get_transaction [toolu_1] (unavailable)" in (
        result.diagnosis.summary
    )
    assert result.diagnosis.evidence == []


def test_healthy_is_rejected_when_any_read_failed(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.replay(recorded("settled_reconciled", "case_file"))
    payflow.on(OUTBOX, {"status": 503, "code": "UNAVAILABLE"}, status=503)
    model = ScriptedModel(
        calls(
            tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT),
            tool_use("toolu_2", "get_outbox_events", transaction_id=PAYMENT),
        ),
        answer(verdict("healthy", "toolu_1")),
        answer(verdict("healthy", "toolu_1")),
    )
    result = agent(api, model, tmp_path).diagnose(PAYMENT)
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    feedback = model.requests[-1]["messages"][-1]["content"]
    assert "healthy needs every PayFlow read to succeed" in feedback
    assert "get_outbox_events [toolu_2] (unavailable)" in feedback


def test_a_grounded_non_healthy_verdict_still_stands(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.replay(recorded("settled_reconciled", "case_file"))
    payflow.on(OUTBOX, {"status": 503}, status=503)
    model = ScriptedModel(
        calls(
            tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT),
            tool_use("toolu_2", "get_outbox_events", transaction_id=PAYMENT),
        ),
        answer(verdict("webhook_delivery_failing", "toolu_1")),
    )
    result = agent(api, model, tmp_path).diagnose(PAYMENT)
    assert result.diagnosis.classification is Classification.WEBHOOK_DELIVERY_FAILING
    assert result.outcome == "diagnosed"


def test_a_refused_key_says_to_check_it(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.on(CASE_FILE, {"status": 401, "code": "UNAUTHORIZED"}, status=401)
    model = ScriptedModel(
        read_transaction(),
        answer(verdict("healthy", "toolu_1")),
        answer(verdict("healthy", "toolu_1")),
    )
    result = agent(api, model, tmp_path).diagnose(PAYMENT)
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert "get_transaction [toolu_1] (auth_error)" in result.diagnosis.summary
    assert result.diagnosis.recommended_action.startswith("Check PAYFLOW_API_KEY")


def test_not_found_is_still_evidence(api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path) -> None:
    payflow.replay(recorded("common", "error_case_file_not_found"))
    missing = recorded("common", "error_case_file_not_found")["request"]["path"].split("/")[3]
    found = {**verdict("needs_human_review", "toolu_1"), "transaction_id": missing}
    model = ScriptedModel(
        calls(tool_use("toolu_1", "get_transaction", transaction_id=missing)), answer(found)
    )
    result = agent(api, model, tmp_path).diagnose(missing)
    assert result.outcome == "diagnosed"
    assert [item.tool_call_id for item in result.diagnosis.evidence] == ["toolu_1"]


def test_a_runbook_outage_does_not_block_healthy(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    payflow.replay(recorded("settled_reconciled", "case_file"))
    model = ScriptedModel(
        calls(
            tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT),
            tool_use("toolu_2", "search_runbooks", query="settled payment"),
        ),
        answer(verdict("healthy", "toolu_1")),
    )
    result = agent(api, model, tmp_path, runbooks=True).diagnose(PAYMENT)
    assert result.diagnosis.classification is Classification.HEALTHY


@pytest.mark.parametrize("proposal", [None, "case-1"])
def test_the_fallback_keeps_the_key_hint_and_any_proposal(proposal: str | None) -> None:
    unread = (UnreadCall("toolu_1", "get_transaction", "auth_error"),)
    fallback = needs_human_review(
        PAYMENT, "the answer was rejected", proposal_id=proposal, unread=unread
    )
    assert fallback.recommended_action.startswith("Check PAYFLOW_API_KEY")
    if proposal:
        assert f"review case {proposal}" in fallback.recommended_action
        assert fallback.proposal_id == proposal
