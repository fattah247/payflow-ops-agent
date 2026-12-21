import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from payflow_ops_agent.tracing import TraceRecorder, read_trace, render_trace
from payflow_ops_agent.tracing.events import DiagnosisMade, ModelCall, RunFinished, ToolCall, Usage


def ticking_clock() -> Iterator[datetime]:
    start = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
    for second in range(1000):
        yield start + timedelta(seconds=second)


def write_sample_run(trace_dir: Path, model: str = "claude-opus-5-5") -> Path:
    clock = ticking_clock()
    with TraceRecorder(trace_dir, run_id="run-1", clock=lambda: next(clock)) as trace:
        trace.run_started(
            transaction_id="tx-1",
            model=model,
            allow_proposals=False,
            limits={"max_tool_calls": 8, "max_cost_usd": 0.5},
        )
        trace.model_call(
            step=1,
            model=model,
            stop_reason="tool_use",
            latency_ms=1200,
            usage=Usage(input_tokens=1000, output_tokens=100),
        )
        trace.tool_call(
            step=1,
            tool_call_id="toolu_1",
            tool="get_transaction",
            arguments={"transaction_id": "tx-1"},
            ok=True,
            summary="payment CAPTURED; needs action: no",
            error_kind=None,
            latency_ms=85,
        )
        trace.model_call(
            step=2,
            model=model,
            stop_reason="end_turn",
            latency_ms=900,
            usage=Usage(input_tokens=1500, output_tokens=300, cache_read_input_tokens=1000),
        )
        trace.diagnosis(
            classification="healthy",
            confidence=0.9,
            evidence=["toolu_1"],
            attempts=1,
            fell_back=False,
        )
        trace.run_finished(outcome="diagnosed", latency_ms=2300)
    return trace.path


def test_writes_one_json_line_per_event(tmp_path: Path) -> None:
    path = write_sample_run(tmp_path)
    assert path == tmp_path / "run-1.jsonl"
    lines = path.read_text().splitlines()
    assert [json.loads(line)["type"] for line in lines] == [
        "run_started",
        "model_call",
        "tool_call",
        "model_call",
        "diagnosis",
        "run_finished",
    ]
    assert all(json.loads(line)["run_id"] == "run-1" for line in lines)


def test_reads_back_typed_events_with_totals(tmp_path: Path) -> None:
    events = read_trace(write_sample_run(tmp_path))
    assert isinstance(events[1], ModelCall)
    assert events[1].cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1_000_000)
    assert isinstance(events[2], ToolCall)
    assert events[2].arguments == {"transaction_id": "tx-1"}
    assert isinstance(events[4], DiagnosisMade)
    finished = events[-1]
    assert isinstance(finished, RunFinished)
    assert finished.model_calls == 2
    assert finished.tool_calls == 1
    assert finished.usage == Usage(
        input_tokens=2500, output_tokens=400, cache_read_input_tokens=1000
    )
    first, second = events[1], events[3]
    assert isinstance(first, ModelCall)
    assert isinstance(second, ModelCall)
    assert first.cost_usd is not None
    assert second.cost_usd is not None
    assert finished.cost_usd == pytest.approx(first.cost_usd + second.cost_usd)


def test_unknown_model_makes_total_cost_unknown(tmp_path: Path) -> None:
    finished = read_trace(write_sample_run(tmp_path, model="unlisted-model"))[-1]
    assert isinstance(finished, RunFinished)
    assert finished.cost_usd is None


def test_writing_outside_the_context_is_an_error(tmp_path: Path) -> None:
    trace = TraceRecorder(tmp_path)
    with pytest.raises(RuntimeError, match="not open"):
        trace.run_finished(outcome="x", latency_ms=1)


def test_each_line_is_flushed_while_the_run_is_going(tmp_path: Path) -> None:
    with TraceRecorder(tmp_path, run_id="live") as trace:
        trace.run_started(transaction_id="tx", model="m", allow_proposals=False, limits={})
        assert len((tmp_path / "live.jsonl").read_text().splitlines()) == 1


def test_bad_line_names_the_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "nope"}\n')
    with pytest.raises(ValueError, match=r"bad.jsonl:1"):
        read_trace(path)


def test_render_shows_steps_and_outcome(tmp_path: Path) -> None:
    text = render_trace(read_trace(write_sample_run(tmp_path)))
    lines = text.splitlines()
    assert lines[0] == (
        "run run-1 · transaction tx-1 · model claude-opus-5-5 · proposals off"
        " · limits: max_tool_calls 8, max_cost_usd 0.5"
    )
    assert lines[1] == "   1  model     1.2s  in 1,000 out 100  $0.0060  stop=tool_use"
    assert lines[2] == (
        "   1  tool      85ms  get_transaction(transaction_id=tx-1) [toolu_1] ok:"
        " payment CAPTURED; needs action: no"
    )
    assert "cache r 1,000 w 0" in lines[3]
    assert lines[4] == ("diagnosis healthy · confidence 0.90 · attempts 1 · evidence toolu_1")
    assert lines[5].startswith("finished diagnosed · 1 tool calls · 2 model calls")
    assert lines[5].endswith("· 2.3s")


def test_render_strips_terminal_escapes(tmp_path: Path) -> None:
    with TraceRecorder(tmp_path, run_id="esc") as trace:
        trace.tool_call(
            step=1,
            tool_call_id="toolu_1",
            tool="get_transaction",
            arguments={"transaction_id": "tx\x1b[2J"},
            ok=False,
            summary="error: \x1b[31mred\x1b[0m\nsecond line\x07",
            error_kind="payflow_error",
            latency_ms=5,
        )
    [line] = render_trace(read_trace(trace.path)).splitlines()
    assert "\x1b" not in line
    assert "\x07" not in line
    assert line.endswith("error: red second line ")


def test_mcp_session_trace_reads_back_and_renders(tmp_path: Path) -> None:
    clock = ticking_clock()
    with TraceRecorder(tmp_path, run_id="mcp-1", clock=lambda: next(clock)) as trace:
        trace.session_started(
            allow_proposals=False, max_tool_calls=50, tools=["get_transaction", "get_outbox_events"]
        )
        trace.tool_call(
            step=1,
            tool_call_id="mcp-1-call-1",
            tool="get_transaction",
            arguments={"transaction_id": "tx-1"},
            ok=True,
            summary="payment CAPTURED; needs action: no",
            error_kind=None,
            latency_ms=40,
        )
        trace.session_finished(over_limit=2, latency_ms=61_000)
    events = read_trace(trace.path)
    assert [event.type for event in events] == ["session_started", "tool_call", "session_finished"]
    lines = render_trace(events).splitlines()
    assert lines[0] == (
        "mcp session mcp-1 · proposals off · limit 50 tool calls"
        " · tools: get_transaction, get_outbox_events"
    )
    assert lines[2] == "session finished · 1 tool calls (2 over the limit, not run) · 61.0s"
