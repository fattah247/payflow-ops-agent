"""Writes one run's trace as JSON Lines and keeps its running totals."""

import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Self

from pydantic import JsonValue

from payflow_ops_agent.tracing.events import (
    TRACE_EVENT,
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
from payflow_ops_agent.tracing.pricing import estimate_cost

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


class TraceRecorder:
    """Writes one run's events to `<trace_dir>/<run_id>.jsonl`, flushing each line as it goes."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        run_id: str | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex
        self.path = trace_dir / f"{self.run_id}.jsonl"
        self._clock = clock
        self._file: IO[str] | None = None
        self.model_calls = 0
        self.tool_calls = 0
        self.usage = Usage()
        self.cost_usd: float | None = 0.0

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A fresh file per run: a replay reuses its recording's run id; appending mixed two runs.
        self._file = self.path.open("w", encoding="utf-8")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def run_started(
        self,
        *,
        transaction_id: str,
        model: str,
        allow_proposals: bool,
        limits: Mapping[str, float],
        request: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self._write(
            RunStarted(
                run_id=self.run_id,
                at=self._clock(),
                transaction_id=transaction_id,
                model=model,
                allow_proposals=allow_proposals,
                limits=dict(limits),
                request=dict(request or {}),
            )
        )

    def model_call(
        self,
        *,
        step: int,
        model: str,
        stop_reason: str | None,
        latency_ms: float,
        usage: Usage,
        request_id: str | None = None,
        max_tokens: int | None = None,
        prompt_estimate: int | None = None,
    ) -> ModelCall:
        cost = estimate_cost(model, usage)
        self.model_calls += 1
        self.usage = self.usage + usage
        self.cost_usd = None if cost is None or self.cost_usd is None else self.cost_usd + cost
        event = ModelCall(
            run_id=self.run_id,
            at=self._clock(),
            step=step,
            model=model,
            stop_reason=stop_reason,
            latency_ms=latency_ms,
            usage=usage,
            cost_usd=cost,
            request_id=request_id,
            max_tokens=max_tokens,
            prompt_estimate=prompt_estimate,
        )
        self._write(event)
        return event

    def tool_call(
        self,
        *,
        step: int,
        tool_call_id: str,
        tool: str,
        arguments: Mapping[str, JsonValue],
        ok: bool,
        summary: str,
        error_kind: str | None,
        latency_ms: float,
    ) -> None:
        self.tool_calls += 1
        self._write(
            ToolCall(
                run_id=self.run_id,
                at=self._clock(),
                step=step,
                tool_call_id=tool_call_id,
                tool=tool,
                arguments=dict(arguments),
                ok=ok,
                summary=summary,
                error_kind=error_kind,
                latency_ms=latency_ms,
            )
        )

    def diagnosis(
        self,
        *,
        classification: str,
        confidence: float,
        evidence: list[str],
        attempts: int,
        fell_back: bool,
    ) -> None:
        self._write(
            DiagnosisMade(
                run_id=self.run_id,
                at=self._clock(),
                classification=classification,
                confidence=confidence,
                evidence=evidence,
                attempts=attempts,
                fell_back=fell_back,
            )
        )

    def run_finished(self, *, outcome: str, latency_ms: float, note: str | None = None) -> None:
        self._write(
            RunFinished(
                run_id=self.run_id,
                at=self._clock(),
                outcome=outcome,
                model_calls=self.model_calls,
                tool_calls=self.tool_calls,
                usage=self.usage,
                cost_usd=self.cost_usd,
                latency_ms=latency_ms,
                note=note,
            )
        )

    def session_started(
        self, *, allow_proposals: bool, max_tool_calls: int, tools: list[str]
    ) -> None:
        self._write(
            SessionStarted(
                run_id=self.run_id,
                at=self._clock(),
                allow_proposals=allow_proposals,
                max_tool_calls=max_tool_calls,
                tools=tools,
            )
        )

    def session_finished(self, *, over_limit: int, latency_ms: float) -> None:
        self._write(
            SessionFinished(
                run_id=self.run_id,
                at=self._clock(),
                tool_calls=self.tool_calls,
                over_limit=over_limit,
                latency_ms=latency_ms,
            )
        )

    def _write(self, event: TraceEvent) -> None:
        if self._file is None:
            raise RuntimeError("TraceRecorder is not open; use it as a context manager")
        self._file.write(event.model_dump_json() + "\n")
        self._file.flush()


def read_trace(path: Path) -> list[TraceEvent]:
    events = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                events.append(TRACE_EVENT.validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: not a trace event ({exc})") from exc
    return events
