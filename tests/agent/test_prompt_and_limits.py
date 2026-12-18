import json

import pytest

from payflow_ops_agent.agent import Limits
from payflow_ops_agent.agent.prompt import _strip, answer_schema, system_prompt
from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.settings import Settings


def test_answer_schema_has_no_constraints_structured_outputs_reject() -> None:
    text = json.dumps(answer_schema())
    for key in ("minLength", "maxLength", "minimum", "maximum", "maxItems", '"default"'):
        assert key not in text
    schema = answer_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Evidence"]["additionalProperties"] is False
    assert "confidence" in schema["required"]


def test_strip_keeps_properties_named_like_keywords() -> None:
    schema = {"properties": {"default": {"type": "string", "maxLength": 3}}}
    assert _strip(schema) == {"properties": {"default": {"type": "string"}}}


def test_system_prompt_states_the_budget_and_the_data_rule() -> None:
    prompt = system_prompt(5)
    assert "at most 5 tool calls" in prompt
    assert "never" in prompt


def test_limits_cap_tool_calls_at_eight() -> None:
    with pytest.raises(ValueError, match="1 to 8"):
        Limits(max_tool_calls=9)
    assert Limits().max_model_calls == 10


def test_limits_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_TOOL_CALLS", "4")
    monkeypatch.setenv("AGENT_MAX_COST_USD", "0.25")
    limits = Limits.from_settings(Settings(_env_file=None))
    assert limits.max_tool_calls == 4
    assert limits.max_cost_usd == 0.25


def test_system_prompt_names_pending_with_error_as_unknown_outcome() -> None:
    prompt = system_prompt(8)
    assert "still PENDING with a lastError" in prompt
    assert "needsAction can be false" in prompt


def section(prompt: str, name: str) -> str:
    start = prompt.index(f"- {name}:")
    end = prompt.find("\n- ", start + 1)
    return prompt[start : end if end != -1 else len(prompt)]


def test_every_classification_is_defined_with_an_action() -> None:
    prompt = system_prompt(8)
    for classification in Classification:
        assert "Recommend:" in section(prompt, classification.value)


def test_provider_outcome_unknown_covers_both_shapes_and_never_reverses() -> None:
    text = section(system_prompt(8), "provider_outcome_unknown")
    assert "PENDING with a lastError while the outbox worker" in text
    assert "While PENDING: wait for the outbox worker; no action." in text
    assert "NEEDS_REVIEW with an open PROVIDER_OUTCOME_UNKNOWN" in text
    assert "When NEEDS_REVIEW: an operator's RETRY_PROVIDER_CALL" in text
    assert "Never a reversal." in text
    assert "sweeper" not in system_prompt(8)


def test_only_a_held_case_allowing_require_reversal_means_a_reversal() -> None:
    prompt = system_prompt(8)
    text = section(prompt, "unknown_outcome_needs_reversal")
    assert "held in MANUAL_REVIEW" in text
    assert "allowedActions include" in text
    assert "REQUIRE_REVERSAL" in text
    others = [c for c in Classification if c is not Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL]
    for classification in others:
        assert "reversal is right" not in section(prompt, classification.value)


def test_outbox_stuck_and_statement_line_missing_follow_payflow() -> None:
    prompt = system_prompt(8)
    assert "POST /api/outbox/run" in section(prompt, "outbox_stuck")
    missing = section(prompt, "statement_line_missing")
    assert "MISSING_CREDIT" in missing
    assert "UNMATCHED_CREDIT" in missing
    assert "*_REPLAYED" in section(prompt, "healthy")
