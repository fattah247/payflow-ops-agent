from pathlib import Path

import pytest

from payflow_ops_agent import __version__
from payflow_ops_agent.cli import main
from payflow_ops_agent.tracing import TraceRecorder


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"ops-agent {__version__}"


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "trace" in capsys.readouterr().out


def test_trace_show_prints_the_trace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with TraceRecorder(tmp_path, run_id="r1") as trace:
        trace.run_started(transaction_id="tx-9", model="m", allow_proposals=True, limits={})
        trace.run_finished(outcome="diagnosed", latency_ms=10)
    assert main(["trace", "show", str(trace.path)]) == 0
    out = capsys.readouterr().out
    assert "transaction tx-9" in out
    assert "proposals on" in out
    assert "finished diagnosed" in out


def test_trace_show_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["trace", "show", str(tmp_path / "none.jsonl")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_trace_show_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    assert main(["trace", "show", str(bad)]) == 2
    assert "bad.jsonl:1" in capsys.readouterr().err
