import json

import pytest

from payflow_ops_agent.agent import Limits
from payflow_ops_agent.agent.prompt import _strip, answer_schema, system_prompt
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


def test_system_prompt_separates_the_two_unknown_outcome_classes() -> None:
    prompt = system_prompt(8)
    unknown = prompt[
        prompt.index("- provider_outcome_unknown:") : prompt.index("- unknown_outcome")
    ]
    assert "is not held" in unknown
    assert "RETRY_PROVIDER_CALL" in unknown
    assert "never a reversal" in unknown
    reversal = prompt[prompt.index("- unknown_outcome_needs_reversal:") : prompt.index("- ledger")]
    assert "held (MANUAL_REVIEW)" in reversal
