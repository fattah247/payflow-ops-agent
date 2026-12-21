"""What every agent tool is: a typed input, a typed output with a short summary, a JSON schema."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from payflow_ops_agent.tools.payflow_api import PayFlowApi


class ToolUnavailableError(Exception):
    """A tool's own backend is down or not installed (not PayFlow): the run goes on without it."""


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    def summary(self) -> str:
        """One line for traces and logs: what the tool found, not the whole payload."""
        raise NotImplementedError


@dataclass(frozen=True)
class Tool[InputT: ToolInput, OutputT: ToolOutput]:
    name: str
    description: str
    input_model: type[InputT]
    handler: Callable[[PayFlowApi, InputT], OutputT]
    writes: bool = False

    def input_schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def definition(self) -> dict[str, Any]:
        """The tool as the Messages API expects it."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema(),
        }
