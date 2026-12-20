"""Settings for the smoke tests, which run against a live compose stack (tests/smoke/README.md).

Everything comes from SMOKE_* variables, never from PAYFLOW_* or ANTHROPIC_*: the shared test
fixture clears those, and a smoke run must never pick up a real Anthropic key.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from .fake_model import FakeModel


@dataclass(frozen=True)
class Stack:
    dev_payflow: str
    seeded_payflow: str
    dev_api: str
    runbook_db: str
    agent_key: str
    api_key: str
    docs_dir: Path
    containers: tuple[str, ...]
    fake_model_port: int

    def payflow(self, world: str) -> str:
        return self.dev_payflow if world == "dev" else self.seeded_payflow


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set (see tests/smoke/README.md)")
    return value


@pytest.fixture(scope="session")
def stack() -> Stack:
    return Stack(
        dev_payflow=os.environ.get("SMOKE_DEV_PAYFLOW", "http://localhost:38080"),
        seeded_payflow=os.environ.get("SMOKE_SEEDED_PAYFLOW", "http://localhost:48080"),
        dev_api=os.environ.get("SMOKE_DEV_API", "http://localhost:38000"),
        runbook_db=os.environ.get(
            "SMOKE_RUNBOOK_DB", "postgresql://ops_agent:ops_agent@localhost:35433/ops_agent"
        ),
        agent_key=_required("SMOKE_AGENT_KEY"),
        api_key=_required("SMOKE_API_KEY"),
        docs_dir=Path(os.environ.get("SMOKE_PAYFLOW_DOCS_DIR", "../Payflow-reliability")),
        containers=tuple(os.environ.get("SMOKE_CONTAINERS", "").split()),
        fake_model_port=int(os.environ.get("SMOKE_FAKE_MODEL_PORT", "39999")),
    )


@pytest.fixture(scope="session")
def fake_model(stack: Stack) -> Iterator[FakeModel]:
    with FakeModel(port=stack.fake_model_port) as model:
        yield model
