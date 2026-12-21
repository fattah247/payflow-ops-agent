"""The prompt estimate is never below a recorded prompt's real size (ADR 002)."""

import json
from datetime import UTC, datetime
from pathlib import Path

from payflow_ops_agent.agent.budget import (
    NEW_CHARS_PER_TOKEN,
    NEW_TURN_TOKENS,
    estimate_new_tokens,
)
from payflow_ops_agent.evals.golden import load_golden
from payflow_ops_agent.evals.runner import replay_all

ROOT = Path(__file__).parents[2]


def test_new_content_is_counted_high_with_a_cost_per_turn() -> None:
    assert estimate_new_tokens(0) == NEW_TURN_TOKENS
    assert estimate_new_tokens(3000) == 2000 + NEW_TURN_TOKENS
    # Above the 0.588 tokens per character the recorded runs used.
    assert 1 / NEW_CHARS_PER_TOKEN > 0.588


def test_no_recorded_prompt_is_underestimated(tmp_path: Path) -> None:
    golden = load_golden(ROOT / "evals" / "golden.yaml")
    report = replay_all(
        golden, ROOT / "evals" / "recordings", tmp_path, now=lambda: datetime.now(UTC)
    )
    summary = report.summary
    assert summary.replay_errors == 0
    estimates = [pair for run in report.runs for pair in run.prompt_estimates]
    # One estimate per recorded model call, so no call goes unchecked.
    recorded_calls = sum(
        len(json.loads(path.read_text())["model_exchanges"])
        for path in (ROOT / "evals" / "recordings").glob("*.json")
    )
    assert len(estimates) == recorded_calls
    assert summary.prompt_underestimates == 0
    # Erring high, but not wildly: within 20% of the real size on every call.
    assert max(pair.estimate / pair.actual for pair in estimates) < 1.2
