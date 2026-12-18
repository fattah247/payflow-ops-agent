import os

import pytest


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see the developer's PayFlow or Anthropic settings."""
    for name in list(os.environ):
        if name.startswith(("PAYFLOW_", "ANTHROPIC_")):
            monkeypatch.delenv(name)
