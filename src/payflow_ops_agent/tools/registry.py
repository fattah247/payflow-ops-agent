"""Runs tools by name: allowlist, argument validation, and PayFlow failures turned into data."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from payflow_ops_agent.payflow_client import (
    PayFlowAuthError,
    PayFlowConnectionError,
    PayFlowError,
    PayFlowNotFoundError,
    PayFlowProtocolError,
    PayFlowServerError,
    PayFlowTimeoutError,
)
from payflow_ops_agent.tools.base import Tool, ToolOutput, ToolUnavailableError
from payflow_ops_agent.tools.payflow_api import PayFlowApi, PayFlowGapError

ErrorKind = Literal[
    "not_allowed",
    "invalid_arguments",
    "not_found",
    "payflow_error",
    "payflow_gap",
    "unavailable",
    "auth_error",
]

# PayFlow answered nothing usable: no connection, no answer in time, a 5xx after retries, or a
# 2xx body that isn't what the call expects. None of these says anything about the payment.
_UNREADABLE = (
    PayFlowConnectionError,
    PayFlowTimeoutError,
    PayFlowServerError,
    PayFlowProtocolError,
)


class ToolError(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ErrorKind
    message: str


@dataclass(frozen=True)
class ToolOutcome:
    tool: str
    output: ToolOutput | None = None
    error: ToolError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def summary(self) -> str:
        if self.output is not None:
            return self.output.summary()
        assert self.error is not None
        return f"error ({self.error.kind}): {self.error.message}"

    def content(self) -> JsonValue:
        """What the model sees: the typed output as JSON, or the error."""
        if self.output is not None:
            return self.output.model_dump(mode="json", exclude_none=True)
        assert self.error is not None
        return {"error": self.error.model_dump(mode="json")}


class ToolBox:
    """The tools one run may use. A tool outside the allowlist is neither shown nor run."""

    def __init__(
        self,
        api: PayFlowApi,
        tools: Sequence[Tool[Any, Any]],
        allow: Collection[str] | None = None,
        *,
        allow_writes: bool = False,
    ) -> None:
        names = [tool.name for tool in tools]
        writes = [tool.name for tool in tools if tool.writes]
        if writes and not allow_writes:
            raise ValueError(f"write tools need a run that allows them: {writes}")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tool names: {names}")
        allowed = set(names) if allow is None else set(allow)
        unknown = allowed - set(names)
        if unknown:
            raise ValueError(f"allowlist names unknown tools: {sorted(unknown)}")
        self._api = api
        self._tools = {tool.name: tool for tool in tools if tool.name in allowed}
        self.allows_writes = allow_writes

    def with_tools(self, extra: Sequence[Tool[Any, Any]], *, allow_writes: bool) -> "ToolBox":
        """The same toolbox plus `extra`, e.g. a run's own write tool."""
        return ToolBox(self._api, [*self._tools.values(), *extra], allow_writes=allow_writes)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self) -> list[dict[str, Any]]:
        return [tool.definition() for tool in self._tools.values()]

    def writes(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.writes

    def run(self, name: str, arguments: Mapping[str, object]) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return _failed(name, "not_allowed", f"{name} is not a tool this run may use")
        try:
            parsed = tool.input_model.model_validate(dict(arguments))
        except ValidationError as exc:
            return _failed(name, "invalid_arguments", _validation_message(exc))
        try:
            return ToolOutcome(tool=name, output=tool.handler(self._api, parsed))
        except PayFlowGapError as exc:
            return _failed(name, "payflow_gap", str(exc))
        except ToolUnavailableError as exc:
            return _failed(name, "unavailable", str(exc))
        except _UNREADABLE as exc:
            return _failed(name, "unavailable", str(exc))
        except PayFlowAuthError as exc:
            # The AGENT key may make every allowlisted call, so a 401 or 403 is misconfiguration.
            return _failed(name, "auth_error", f"{exc} (check PAYFLOW_API_KEY)")
        except PayFlowNotFoundError as exc:
            return _failed(name, "not_found", str(exc))
        except PayFlowError as exc:
            return _failed(name, "payflow_error", str(exc))


def _failed(name: str, kind: ErrorKind, message: str) -> ToolOutcome:
    return ToolOutcome(tool=name, error=ToolError(kind=kind, message=message))


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False, include_input=False):
        where = ".".join(str(part) for part in error["loc"]) or "arguments"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)
