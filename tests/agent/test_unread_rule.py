"""The prompt tells the model the same `healthy` rule the validator enforces."""

import pytest

from payflow_ops_agent.agent.prompt import (
    NOT_PAYFLOW_READS,
    blocks_healthy,
    system_prompt,
    unread_rule,
)
from payflow_ops_agent.diagnosis import UNREAD_KINDS
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.runbook_tool import SEARCH_RUNBOOKS
from payflow_ops_agent.tools.write_tools import PROPOSE_REVERSAL

PAYFLOW_TOOLS = [tool.name for tool in READ_TOOLS] + [PROPOSE_REVERSAL]
PROMPT = system_prompt(8)
RULE = unread_rule()


@pytest.mark.parametrize("proposals", [False, True])
def test_the_prompt_carries_the_rule(proposals: bool) -> None:
    assert RULE in system_prompt(8, proposals=proposals)


def test_the_rule_names_every_kind_and_only_the_exempt_tools() -> None:
    for kind in UNREAD_KINDS:
        assert f"`{kind}`" in RULE
    for tool in NOT_PAYFLOW_READS:
        assert f"`{tool}`" in RULE
    for tool in PAYFLOW_TOOLS:
        assert tool not in RULE


@pytest.mark.parametrize("kind", sorted(UNREAD_KINDS))
@pytest.mark.parametrize("tool", PAYFLOW_TOOLS)
def test_a_failed_payflow_read_blocks_healthy(tool: str, kind: str) -> None:
    assert blocks_healthy(tool, kind)


@pytest.mark.parametrize("kind", sorted(UNREAD_KINDS))
def test_a_failed_runbook_search_does_not(kind: str) -> None:
    assert SEARCH_RUNBOOKS in NOT_PAYFLOW_READS
    assert not blocks_healthy(SEARCH_RUNBOOKS, kind)


@pytest.mark.parametrize(
    "kind", [None, "not_found", "payflow_error", "payflow_gap", "invalid_arguments"]
)
def test_other_outcomes_never_block_healthy(kind: str | None) -> None:
    assert not blocks_healthy("get_transaction", kind)
