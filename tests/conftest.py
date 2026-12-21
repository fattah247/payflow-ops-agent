import os
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from payflow_ops_agent.payflow_client import PayFlowClient, RetryPolicy
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox

from .tools.fake_payflow import NOW, FakePayFlow

# tests/smoke runs against a live stack, only through `make smoke` (OPS_SMOKE=1).
collect_ignore_glob = [] if os.environ.get("OPS_SMOKE") == "1" else ["smoke/*"]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see the developer's PayFlow, Anthropic or agent settings."""
    for name in list(os.environ):
        if name.startswith(
            (
                "PAYFLOW_",
                "ANTHROPIC_",
                "AGENT_",
                "TRACE_DIR",
                "RUNBOOK_",
                "EMBEDDING_",
                "MCP_",
                "OPS_AGENT_",
            )
        ):
            monkeypatch.delenv(name)


@pytest.fixture
def payflow() -> FakePayFlow:
    return FakePayFlow()


@pytest.fixture
def make_api(payflow: FakePayFlow) -> Callable[..., PayFlowApi]:
    def build(**kwargs: Any) -> PayFlowApi:
        client = PayFlowClient(
            "http://payflow.test",
            SecretStr("agent-key"),
            retry=RetryPolicy(max_retries=0),
            transport=httpx.MockTransport(payflow),
        )
        return PayFlowApi(client, clock=lambda: NOW, **kwargs)

    return build


@pytest.fixture
def api(make_api: Callable[..., PayFlowApi]) -> PayFlowApi:
    return make_api()


@pytest.fixture
def toolbox(api: PayFlowApi) -> ToolBox:
    return ToolBox(api, READ_TOOLS)
