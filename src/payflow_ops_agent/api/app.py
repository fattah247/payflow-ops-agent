"""The HTTP API: POST /diagnoses runs the agent on one payment, GET /healthz says it's up."""

import hmac
from collections.abc import Callable
from typing import Annotated
from uuid import UUID

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from payflow_ops_agent import __version__
from payflow_ops_agent.agent import Agent, RunResult
from payflow_ops_agent.diagnosis import Diagnosis, PossibleProposal
from payflow_ops_agent.tracing import Usage

# The agent for a run, by whether that run may propose a reversal.
AgentFor = Callable[[bool], Agent]


class DiagnosisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: UUID = Field(description="The PayFlow payment intent to investigate.")
    task: str | None = Field(
        default=None, max_length=2000, description='What looks wrong, e.g. "it looks stuck".'
    )
    allow_proposals: bool = Field(
        default=False,
        description="Let the agent propose a reversal. Refused (403) unless the server allows"
        " proposals. A different operator still approves or rejects it in PayFlow.",
    )


class RunSummary(BaseModel):
    outcome: str
    attempts: int
    tool_calls: int
    model_calls: int
    usage: Usage
    cost_usd: float | None
    note: str | None
    possible_proposal: PossibleProposal | None


class DiagnosisResponse(BaseModel):
    trace_id: str
    diagnosis: Diagnosis
    run: RunSummary


class Health(BaseModel):
    status: str
    version: str


def create_app(agent_for: AgentFor, *, api_key: SecretStr, allow_proposals: bool) -> FastAPI:
    expected = api_key.get_secret_value().encode()

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        given = (x_api_key or "").encode()
        if not hmac.compare_digest(given, expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong X-API-Key")

    app = FastAPI(title="payflow-ops-agent", version=__version__)

    @app.get("/healthz")
    def healthz() -> Health:
        return Health(status="ok", version=__version__)

    @app.post("/diagnoses", dependencies=[Depends(require_key)])
    def diagnose(request: DiagnosisRequest) -> DiagnosisResponse:
        if request.allow_proposals and not allow_proposals:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "this server doesn't allow proposals (OPS_AGENT_API_ALLOW_PROPOSALS)",
            )
        agent = agent_for(request.allow_proposals)
        return response_for(agent.diagnose(str(request.transaction_id), request.task))

    return app


def response_for(result: RunResult) -> DiagnosisResponse:
    return DiagnosisResponse(
        trace_id=result.run_id,
        diagnosis=result.diagnosis,
        run=RunSummary(
            outcome=result.outcome,
            attempts=result.attempts,
            tool_calls=result.tool_calls,
            model_calls=result.model_calls,
            usage=result.usage,
            cost_usd=result.cost_usd,
            note=result.note,
            possible_proposal=result.possible_proposal,
        ),
    )


def run_server(app: FastAPI, host: str, port: int) -> None:
    uvicorn.run(app, host=host, port=port)
