"""The records of a run's JSON Lines trace, one per line."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=(
                self.cache_creation_input_tokens + other.cache_creation_input_tokens
            ),
        )


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    at: datetime


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    transaction_id: str
    model: str
    allow_proposals: bool
    limits: dict[str, float]
    # How the model was asked: max_tokens, thinking, effort. None means the model's default.
    request: dict[str, JsonValue] = {}


class ModelCall(_Event):
    type: Literal["model_call"] = "model_call"
    step: int
    model: str
    stop_reason: str | None
    latency_ms: float
    usage: Usage
    cost_usd: float | None
    request_id: str | None = None
    max_tokens: int | None = None
    # The loop's estimate of this call's prompt, kept so evals can compare it with real usage.
    prompt_estimate: int | None = None


class ToolCall(_Event):
    type: Literal["tool_call"] = "tool_call"
    step: int
    tool_call_id: str
    tool: str
    arguments: dict[str, JsonValue]
    ok: bool
    summary: str
    error_kind: str | None = None
    latency_ms: float


class DiagnosisMade(_Event):
    type: Literal["diagnosis"] = "diagnosis"
    classification: str
    confidence: float
    evidence: list[str]
    attempts: int
    fell_back: bool


class RunFinished(_Event):
    type: Literal["run_finished"] = "run_finished"
    outcome: str
    model_calls: int
    tool_calls: int
    usage: Usage
    cost_usd: float | None
    latency_ms: float
    note: str | None = None


class SessionStarted(_Event):
    """An MCP session: the client's model drives it, so it has tool calls but no model calls."""

    type: Literal["session_started"] = "session_started"
    allow_proposals: bool
    max_tool_calls: int
    tools: list[str]


class SessionFinished(_Event):
    type: Literal["session_finished"] = "session_finished"
    tool_calls: int
    # Calls past the session's limit: traced, never run.
    over_limit: int
    latency_ms: float


TraceEvent = Annotated[
    RunStarted
    | ModelCall
    | ToolCall
    | DiagnosisMade
    | RunFinished
    | SessionStarted
    | SessionFinished,
    Field(discriminator="type"),
]
TRACE_EVENT: TypeAdapter[TraceEvent] = TypeAdapter(TraceEvent)
