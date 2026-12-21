"""A scripted stand-in for the Messages API: answers each request from a list, records requests."""

import json
from collections.abc import Callable, Mapping
from typing import Any

from anthropic.types import Message

Step = Message | Exception | Callable[[Mapping[str, Any]], Message]


def message(
    *blocks: dict[str, Any],
    stop_reason: str = "end_turn",
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "scripted",
            "content": list(blocks),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


def tool_use(tool_call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_call_id, "name": name, "input": arguments}


def calls(*uses: dict[str, Any], input_tokens: int = 100, output_tokens: int = 20) -> Message:
    return message(
        *uses, stop_reason="tool_use", input_tokens=input_tokens, output_tokens=output_tokens
    )


def answer(diagnosis: Mapping[str, Any]) -> Message:
    return message({"type": "text", "text": json.dumps(diagnosis)})


class ScriptedModel:
    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    def create(self, request: Mapping[str, Any]) -> Message:
        # The loop keeps appending to the same messages list; keep what this request saw.
        self.requests.append({**request, "messages": list(request["messages"])})
        if not self.steps:
            raise AssertionError("the model was called more often than the script allows")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, Message):
            return step
        return step(request)


def tool_results(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The tool_result blocks of the last user message, with their JSON parsed."""
    content = request["messages"][-1]["content"]
    return [{**block, "content": json.loads(block["content"])} for block in content]
