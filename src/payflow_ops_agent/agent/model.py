"""The seam between the agent loop and the Messages API, so tests can script the model."""

from collections.abc import Mapping
from typing import Any, Protocol

import anthropic
from anthropic.types import Message

from payflow_ops_agent.settings import MissingSettingError, Settings

NO_CREDENTIALS = (
    "no Anthropic credentials found: set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, or sign in"
    " with an `ant` profile)"
)


class Model(Protocol):
    def create(self, request: Mapping[str, Any]) -> Message: ...


class AnthropicModel:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> "AnthropicModel":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        # With no key here the SDK looks: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, a profile.
        client = anthropic.Anthropic(api_key=key or None)
        # Checked here, so a run stops before any PayFlow call, not at its first model call.
        if not (client.api_key or client.auth_token or client.credentials is not None):
            raise MissingSettingError(NO_CREDENTIALS)
        return cls(client)

    def create(self, request: Mapping[str, Any]) -> Message:
        message: Message = self._client.messages.create(**request)
        return message
