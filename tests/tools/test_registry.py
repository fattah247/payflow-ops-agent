from typing import Any
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from payflow_ops_agent.payflow_client import (
    PayFlowClient,
    PayFlowNotFoundError,
    PayFlowServerError,
)
from payflow_ops_agent.tools.base import Tool, ToolInput, ToolOutput
from payflow_ops_agent.tools.payflow_api import PayFlowApi, PayFlowGapError
from payflow_ops_agent.tools.registry import ToolBox


class EchoInput(ToolInput):
    transaction_id: UUID


class EchoOutput(ToolOutput):
    transaction_id: UUID
    note: str | None = None

    def summary(self) -> str:
        return f"echo {self.transaction_id}"


def echo(api: PayFlowApi, args: EchoInput) -> EchoOutput:
    return EchoOutput(transaction_id=args.transaction_id)


def raising(error: Exception) -> Tool[EchoInput, EchoOutput]:
    def handler(api: PayFlowApi, args: EchoInput) -> EchoOutput:
        raise error

    return Tool("boom", "Always fails.", EchoInput, handler)


ECHO = Tool("echo", "Echo the id back.", EchoInput, echo)
OTHER = Tool("other", "Another tool.", EchoInput, echo)
TX = "1b4e28ba-2fa1-11d2-883f-0016d3cca427"


@pytest.fixture
def api() -> PayFlowApi:
    client = PayFlowClient(
        "http://payflow.test",
        SecretStr("k"),
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    return PayFlowApi(client)


def toolbox(api: PayFlowApi, *tools: Tool[Any, Any], allow: list[str] | None = None) -> ToolBox:
    return ToolBox(api, list(tools), allow)


def test_definition_has_name_description_and_schema(api: PayFlowApi) -> None:
    [definition] = toolbox(api, ECHO).definitions()
    assert definition["name"] == "echo"
    assert definition["description"] == "Echo the id back."
    schema = definition["input_schema"]
    assert schema["type"] == "object"
    assert schema["required"] == ["transaction_id"]
    assert schema["properties"]["transaction_id"]["format"] == "uuid"
    assert schema["additionalProperties"] is False


def test_runs_a_tool_and_returns_typed_output(api: PayFlowApi) -> None:
    outcome = toolbox(api, ECHO).run("echo", {"transaction_id": TX})
    assert outcome.ok
    assert isinstance(outcome.output, EchoOutput)
    assert outcome.summary() == f"echo {TX}"
    assert outcome.content() == {"transaction_id": TX}


def test_allowlist_hides_and_refuses_other_tools(api: PayFlowApi) -> None:
    box = toolbox(api, ECHO, OTHER, allow=["echo"])
    assert box.names == ["echo"]
    outcome = box.run("other", {"transaction_id": TX})
    assert not outcome.ok
    assert outcome.error is not None
    assert outcome.error.kind == "not_allowed"


def test_unknown_tool_is_refused(api: PayFlowApi) -> None:
    outcome = toolbox(api, ECHO).run("transfer_money", {})
    assert outcome.error is not None
    assert outcome.error.kind == "not_allowed"


def test_allowlist_must_name_real_tools(api: PayFlowApi) -> None:
    with pytest.raises(ValueError, match="unknown tools"):
        toolbox(api, ECHO, allow=["echo", "nope"])


def test_duplicate_names_are_rejected(api: PayFlowApi) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        toolbox(api, ECHO, ECHO)


@pytest.mark.parametrize(
    "arguments",
    [{}, {"transaction_id": "not-a-uuid"}, {"transaction_id": TX, "extra": 1}],
)
def test_bad_arguments_are_reported_not_raised(api: PayFlowApi, arguments: dict[str, Any]) -> None:
    outcome = toolbox(api, ECHO).run("echo", arguments)
    assert outcome.error is not None
    assert outcome.error.kind == "invalid_arguments"
    assert outcome.content() == {"error": outcome.error.model_dump()}


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (PayFlowNotFoundError("missing", method="GET", path="/api/x", status=404), "not_found"),
        (PayFlowServerError("down", method="GET", path="/api/x", status=503), "payflow_error"),
        (PayFlowGapError("PAYFLOW GAP 2: no attempt log"), "payflow_gap"),
    ],
)
def test_payflow_failures_become_tool_errors(api: PayFlowApi, error: Exception, kind: str) -> None:
    outcome = toolbox(api, raising(error)).run("boom", {"transaction_id": TX})
    assert outcome.error is not None
    assert outcome.error.kind == kind
    assert outcome.summary().startswith(f"error ({kind})")
