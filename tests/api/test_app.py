"""POST /diagnoses and GET /healthz with FastAPI's TestClient and a scripted model."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from payflow_ops_agent.agent import Agent, Limits
from payflow_ops_agent.api.app import create_app
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tracing import read_trace

from ..agent.scripted_model import ScriptedModel, answer, calls, tool_use
from ..tools.fake_payflow import FakePayFlow, recorded, scenario

HELD: str = scenario("agent")["paymentIntentId"]
CASE: str = recorded("agent", "reversal_request_accepted")["response"]["body"]["id"]
REASON = "The provider reported FAILED after the capture; reverse the payment."
KEY = "test-key-0123456789abcdef"
AUTH = {"X-API-Key": KEY}


def diagnosis(*cited: str, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "transaction_id": HELD,
        "classification": "unknown_outcome_needs_reversal",
        "summary": "Held after the provider contradicted the capture.",
        "evidence": [{"tool_call_id": c, "finding": "see the tool result"} for c in cited],
        "recommended_action": "Propose a reversal for a different operator to approve.",
        "proposal_id": None,
        "confidence": 0.8,
    }
    body.update(overrides)
    return body


class Server:
    """The app plus what it was asked for: which agents it built and what the model saw."""

    def __init__(self, api: PayFlowApi, trace_dir: Path, *, allow_proposals: bool) -> None:
        self.api = api
        self.trace_dir = trace_dir
        self.model = ScriptedModel()
        self.built: list[bool] = []
        app = create_app(self.agent_for, api_key=SecretStr(KEY), allow_proposals=allow_proposals)
        self.client = TestClient(app)

    def agent_for(self, allow_proposals: bool) -> Agent:
        self.built.append(allow_proposals)
        return Agent(
            self.model,
            "claude-opus-5-5",
            ToolBox(self.api, READ_TOOLS),
            Limits(),
            self.trace_dir,
            allow_proposals=allow_proposals,
        )

    def script(self, *steps: Any) -> None:
        self.model.steps.extend(steps)

    def post(self, body: dict[str, Any], headers: dict[str, Any] | None = None) -> Any:
        return self.client.post(
            "/diagnoses", json=body, headers=AUTH if headers is None else headers
        )


@pytest.fixture
def server(api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path) -> Server:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    return Server(api, tmp_path, allow_proposals=False)


@pytest.fixture
def proposing(api: PayFlowApi, payflow: FakePayFlow, tmp_path: Path) -> Server:
    payflow.replay(recorded("agent", "case_file"))
    payflow.replay(recorded("agent", "reversal_request_accepted"))
    return Server(api, tmp_path, allow_proposals=True)


def look() -> Any:
    return calls(tool_use("toolu_1", "get_transaction", transaction_id=HELD))


def posts(payflow: FakePayFlow) -> int:
    return sum(request.method == "POST" for request in payflow.requests)


def test_healthz_needs_no_key(server: Server) -> None:
    response = server.client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_diagnoses_a_payment(server: Server, tmp_path: Path) -> None:
    server.script(look(), answer(diagnosis("toolu_1")))
    response = server.post({"transaction_id": HELD, "task": "it looks stuck"})
    assert response.status_code == 200
    body = response.json()
    assert body["diagnosis"]["classification"] == "unknown_outcome_needs_reversal"
    assert body["diagnosis"]["evidence"][0]["tool_call_id"] == "toolu_1"
    assert body["run"]["outcome"] == "diagnosed"
    assert (body["run"]["tool_calls"], body["run"]["model_calls"]) == (1, 2)
    assert body["run"]["possible_proposal"] is None
    events = read_trace(tmp_path / f"{body['trace_id']}.jsonl")
    assert events[0].type == "run_started"
    assert server.model.requests[0]["messages"][0]["content"] == f"Payment {HELD}. it looks stuck"
    assert server.built == [False]


def test_handing_over_to_a_person_is_still_a_200(server: Server) -> None:
    server.script(answer(diagnosis(classification="healthy")))
    server.script(answer(diagnosis(classification="healthy")))
    response = server.post({"transaction_id": HELD})
    assert response.status_code == 200
    assert response.json()["diagnosis"]["classification"] == "needs_human_review"


@pytest.mark.parametrize(
    "headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY.upper()}, {"X-API-Key": b"\xe9"}]
)
def test_a_missing_or_wrong_key_is_refused(server: Server, headers: dict[str, Any]) -> None:
    response = server.post({"transaction_id": HELD}, headers=headers)
    assert response.status_code == 401
    assert server.built == []


def test_the_key_is_checked_before_the_body(server: Server) -> None:
    response = server.post({"transaction_id": "not-a-uuid"}, headers={})
    assert response.status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {"transaction_id": "not-a-uuid"},
        {},
        {"transaction_id": HELD, "unexpected": 1},
        {"transaction_id": HELD, "task": "x" * 2001},
    ],
)
def test_a_malformed_request_is_422(server: Server, body: dict[str, Any]) -> None:
    response = server.post(body)
    assert response.status_code == 422
    assert server.built == []


def test_proposals_are_refused_unless_the_server_allows_them(
    server: Server, payflow: FakePayFlow
) -> None:
    response = server.post({"transaction_id": HELD, "allow_proposals": True})
    assert response.status_code == 403
    assert "OPS_AGENT_API_ALLOW_PROPOSALS" in response.json()["detail"]
    assert server.built == []
    assert payflow.requests == []


def test_a_server_that_allows_proposals_still_defaults_to_none(proposing: Server) -> None:
    proposing.script(look(), answer(diagnosis("toolu_1")))
    assert proposing.post({"transaction_id": HELD}).status_code == 200
    assert proposing.built == [False]
    tools = [tool["name"] for tool in proposing.model.requests[0]["tools"]]
    assert "propose_reversal" not in tools


def test_proposes_when_both_allow_it(proposing: Server, payflow: FakePayFlow) -> None:
    proposing.script(
        look(),
        calls(tool_use("toolu_2", "propose_reversal", transaction_id=HELD, reason=REASON)),
        answer(diagnosis("toolu_1", "toolu_2", proposal_id=CASE)),
    )
    response = proposing.post({"transaction_id": HELD, "allow_proposals": True})
    assert response.status_code == 200
    assert response.json()["diagnosis"]["proposal_id"] == CASE
    assert proposing.built == [True]
    assert posts(payflow) == 1
