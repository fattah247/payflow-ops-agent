"""The seam between the agent loop and the Messages API, so tests can script the model."""

from collections.abc import Mapping
from typing import Any, Protocol

import anthropic
from anthropic.types import Message

from payflow_ops_agent.settings import Settings


class Model(Protocol):
    def create(self, request: Mapping[str, Any]) -> Message: ...


class AnthropicModel:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> "AnthropicModel":
        key = settings.anthropic_api_key
        # Without a key here the SDK finds one itself (ANTHROPIC_API_KEY, or an `ant` profile).
        client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
        return cls(client)

    def create(self, request: Mapping[str, Any]) -> Message:
        message: Message = self._client.messages.create(**request)
        return message
