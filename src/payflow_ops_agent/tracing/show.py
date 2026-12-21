"""Renders a trace for a person: one line per model call and tool call, then the outcome."""

import re
from collections.abc import Iterable, Mapping

from payflow_ops_agent.tracing.events import (
    DiagnosisMade,
    ModelCall,
    RunFinished,
    RunStarted,
    SessionFinished,
    SessionStarted,
    ToolCall,
    TraceEvent,
    Usage,
)

ARGUMENT_WIDTH = 60


# Summaries and arguments carry PayFlow and model text: no terminal escapes or line breaks.
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def render_trace(events: Iterable[TraceEvent]) -> str:
    return "\n".join(printable(_line(event)) for event in events)


def printable(text: str) -> str:
    """Text safe to print to a terminal: escapes removed, control characters made spaces."""
    return _CONTROL.sub(" ", _ANSI_ESCAPE.sub("", text))


def _line(event: TraceEvent) -> str:
    match event:
        case RunStarted():
            proposals = "on" if event.allow_proposals else "off"
            limits = ", ".join(f"{k} {_number(v)}" for k, v in event.limits.items())
            request = ", ".join(
                f"{k} {'default' if v is None else v}" for k, v in event.request.items()
            )
            return (
                f"run {event.run_id} · transaction {event.transaction_id} · model {event.model}"
                f" · proposals {proposals}"
                + (f" · limits: {limits}" if limits else "")
                + (f" · request: {request}" if request else "")
            )
        case ModelCall():
            return (
                f"  {event.step:>2}  model  {_ms(event.latency_ms):>7}  {_tokens(event.usage)}"
                f"  {_cost(event.cost_usd)}  stop={event.stop_reason}"
            )
        case ToolCall():
            status = "ok" if event.ok else f"error {event.error_kind}"
            return (
                f"  {event.step:>2}  tool   {_ms(event.latency_ms):>7}  {event.tool}"
                f"({_arguments(event.arguments)}) [{event.tool_call_id}] {status}: {event.summary}"
            )
        case DiagnosisMade():
            fallback = " (fell back)" if event.fell_back else ""
            return (
                f"diagnosis {event.classification}{fallback} · confidence {event.confidence:.2f}"
                f" · attempts {event.attempts} · evidence {', '.join(event.evidence) or 'none'}"
            )
        case RunFinished():
            note = f" · {event.note}" if event.note else ""
            return (
                f"finished {event.outcome} · {event.tool_calls} tool calls"
                f" · {event.model_calls} model calls · {_tokens(event.usage)}"
                f" · {_cost(event.cost_usd)} · {_ms(event.latency_ms)}{note}"
            )
        case SessionStarted():
            proposals = "on" if event.allow_proposals else "off"
            return (
                f"mcp session {event.run_id} · proposals {proposals}"
                f" · limit {event.max_tool_calls} tool calls · tools: {', '.join(event.tools)}"
            )
        case SessionFinished():
            over = f" ({event.over_limit} over the limit, not run)" if event.over_limit else ""
            return (
                f"session finished · {event.tool_calls} tool calls{over} · {_ms(event.latency_ms)}"
            )


def _ms(value: float) -> str:
    return f"{value / 1000:.1f}s" if value >= 1000 else f"{value:.0f}ms"


def _tokens(usage: Usage) -> str:
    text = f"in {usage.input_tokens:,} out {usage.output_tokens:,}"
    if usage.cache_read_input_tokens or usage.cache_creation_input_tokens:
        text += (
            f" cache r {usage.cache_read_input_tokens:,} w {usage.cache_creation_input_tokens:,}"
        )
    return text


def _cost(value: float | None) -> str:
    return "cost unknown" if value is None else f"${value:.4f}"


def _number(value: float) -> str:
    return f"{value:g}"


def _arguments(arguments: Mapping[str, object]) -> str:
    text = ", ".join(f"{key}={value}" for key, value in arguments.items())
    return text if len(text) <= ARGUMENT_WIDTH else text[: ARGUMENT_WIDTH - 1] + "…"
