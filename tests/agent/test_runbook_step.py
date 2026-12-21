"""FIX-RUNBOOK-STEP: an answer with a next step but no runbook citation is asked to search once."""

import json
from pathlib import Path
from typing import Any

from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.agent.loop import RUNBOOK_STEP_REQUEST
from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.retrieval.search import Passage
from payflow_ops_agent.retrieval.store import StoreUnavailableError
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import search_runbooks_tool

from ..evals.scripted_runs import runbook_searcher
from ..tools.fake_payflow import FakePayFlow, recorded, scenario
from .scripted_model import ScriptedModel, answer, calls, message, tool_use

PAYMENT: str = scenario("settled_reconciled")["paymentIntentId"]


def verdict(classification: str, *cited: str) -> dict[str, Any]:
    return {
        "transaction_id": PAYMENT,
        "classification": classification,
        "summary": "What the tools showed.",
        "evidence": [{"tool_call_id": c, "finding": "see the tool result"} for c in cited],
        "recommended_action": "The next step.",
        "proposal_id": None,
        "confidence": 0.8,
    }


class DownSearcher:
    commit = "75067db"

    def search(self, query: str, k: int) -> list[Passage]:
        raise StoreUnavailableError("runbook database is down")


def run(
    api: PayFlowApi,
    payflow: FakePayFlow,
    tmp_path: Path,
    *steps: Any,
    limits: Limits | None = None,
    searcher: Any = None,
    retry: bool = True,
) -> tuple[Any, ScriptedModel]:
    payflow.replay(recorded("settled_reconciled", "case_file"))
    tools = ToolBox(api, [*READ_TOOLS, search_runbooks_tool(searcher or runbook_searcher())])
    model = ScriptedModel(*steps)
    agent = Agent(
        model, "claude-opus-5-5", tools, limits or Limits(), tmp_path, runbook_step_retry=retry
    )
    return agent.diagnose(PAYMENT), model


def read() -> Any:
    return calls(tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT))


def search(call_id: str = "toolu_2") -> Any:
    return calls(tool_use(call_id, "search_runbooks", query="PayflowProviderCallsBacklogAging"))


def asked_for_the_step(model: ScriptedModel) -> bool:
    return any(
        message.get("content") == RUNBOOK_STEP_REQUEST
        for request in model.requests
        for message in request["messages"]
    )


def test_an_uncited_step_is_asked_for_once_and_then_cited(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        answer(verdict("outbox_stuck", "toolu_1")),
        search(),
        answer(verdict("outbox_stuck", "toolu_1", "toolu_2")),
    )
    assert asked_for_the_step(model)
    # The retry may call tools: the model has to search before it can cite.
    retry_request = model.requests[2]
    assert "tool_choice" not in retry_request
    assert result.outcome == "diagnosed"
    assert [e.tool_call_id for e in result.diagnosis.evidence] == ["toolu_1", "toolu_2"]
    assert result.attempts == 2


def test_after_the_retry_the_answer_is_taken_as_it_is(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        answer(verdict("outbox_stuck", "toolu_1")),
        answer(verdict("outbox_stuck", "toolu_1")),
    )
    assert asked_for_the_step(model)
    assert result.outcome == "diagnosed"
    assert result.diagnosis.classification is Classification.OUTBOX_STUCK
    assert len(model.requests) == 3


def test_a_rejected_second_answer_never_downgrades_the_first(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, _ = run(
        api,
        payflow,
        tmp_path,
        read(),
        answer(verdict("outbox_stuck", "toolu_1")),
        answer(verdict("outbox_stuck", "toolu_99")),
    )
    assert result.outcome == "diagnosed"
    assert result.diagnosis.classification is Classification.OUTBOX_STUCK
    assert [e.tool_call_id for e in result.diagnosis.evidence] == ["toolu_1"]


def test_healthy_and_human_review_are_never_asked(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    for classification, cited in (("healthy", ("toolu_1",)), ("needs_human_review", ())):
        result, model = run(api, payflow, tmp_path, read(), answer(verdict(classification, *cited)))
        assert not asked_for_the_step(model)
        assert result.diagnosis.classification.value == classification


def test_a_cited_search_needs_no_retry(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        search(),
        answer(verdict("outbox_stuck", "toolu_1", "toolu_2")),
    )
    assert not asked_for_the_step(model)
    assert result.attempts == 1


def test_an_unavailable_search_skips_the_retry(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        search(),
        answer(verdict("outbox_stuck", "toolu_1")),
        searcher=DownSearcher(),
    )
    assert not asked_for_the_step(model)
    assert result.diagnosis.classification is Classification.OUTBOX_STUCK


def test_no_tool_calls_left_skips_the_retry(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        answer(verdict("outbox_stuck", "toolu_1")),
        limits=Limits(max_tool_calls=1),
    )
    assert not asked_for_the_step(model)
    assert result.outcome == "diagnosed"


def test_a_retry_the_token_budget_cannot_fit_keeps_the_first_answer(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    # Two calls of about 5,000 tokens each leave too little of 15,000 for a third.
    big = 5_000
    first = verdict("outbox_stuck", "toolu_1")
    result, model = run(
        api,
        payflow,
        tmp_path,
        calls(tool_use("toolu_1", "get_transaction", transaction_id=PAYMENT), input_tokens=big),
        message({"type": "text", "text": json.dumps(first)}, input_tokens=big),
        limits=Limits(max_total_tokens=15_000),
    )
    # The step was asked for (a second attempt), but its call never fit in the budget.
    assert result.attempts == 2
    assert len(model.requests) == 2
    assert result.outcome == "diagnosed"
    assert result.diagnosis.classification is Classification.OUTBOX_STUCK
    assert [e.tool_call_id for e in result.diagnosis.evidence] == ["toolu_1"]


def test_off_for_replaying_older_recordings(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    _, model = run(
        api,
        payflow,
        tmp_path,
        read(),
        answer(verdict("outbox_stuck", "toolu_1")),
        retry=False,
    )
    assert not asked_for_the_step(model)
    assert len(model.requests) == 2


HELD: str = scenario("agent")["paymentIntentId"]
CASE: str = recorded("agent", "reversal_request_accepted")["response"]["body"]["id"]
REASON = "The provider reported FAILED after the capture; reverse the payment."


def held_verdict(*cited: str) -> dict[str, Any]:
    return {**verdict("unknown_outcome_needs_reversal", *cited), "transaction_id": HELD}


def proposing_run(api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path, *steps: Any) -> Any:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    tools = ToolBox(api, [*READ_TOOLS, search_runbooks_tool(runbook_searcher())])
    agent = Agent(
        ScriptedModel(*steps), "claude-opus-5-5", tools, Limits(), tmp_path, allow_proposals=True
    )
    return agent.diagnose(HELD)


def read_held() -> Any:
    return calls(tool_use("toolu_1", "get_transaction", transaction_id=HELD))


def propose_in_retry() -> Any:
    return calls(tool_use("toolu_2", "propose_reversal", transaction_id=HELD, reason=REASON))


def assert_falls_back_showing(result: Any) -> None:
    assert result.outcome == "fell_back"
    assert result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert result.diagnosis.proposal_id == CASE
    assert f"review case {CASE}" in result.diagnosis.summary


def test_a_proposal_in_the_retry_then_a_rejected_answer_falls_back_showing_it(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    result = proposing_run(
        api,
        payflow,
        tmp_path,
        read_held(),
        answer(held_verdict("toolu_1")),
        propose_in_retry(),
        answer(held_verdict("toolu_99")),
    )
    # The first answer named no proposal, so it can't stand once the retry made one.
    assert_falls_back_showing(result)


def test_a_proposal_in_the_retry_then_a_stop_falls_back_showing_it(
    api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path
) -> None:
    refusal = message({"type": "text", "text": "I can't continue."}, stop_reason="refusal")
    result = proposing_run(
        api,
        payflow,
        tmp_path,
        read_held(),
        answer(held_verdict("toolu_1")),
        propose_in_retry(),
        refusal,
    )
    assert_falls_back_showing(result)
