"""The agent loop: Claude calls read tools under the run's limits, then answers with a Diagnosis."""

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types import Message
from pydantic import JsonValue

from payflow_ops_agent.agent.budget import (
    estimate_new_tokens,
    estimate_tokens,
    output_allowance,
    total_tokens,
)
from payflow_ops_agent.agent.limits import Limits
from payflow_ops_agent.agent.model import Model
from payflow_ops_agent.agent.prompt import (
    answer_schema,
    blocks_healthy,
    over_budget_text,
    system_prompt,
    task_message,
    tool_result_text,
)
from payflow_ops_agent.diagnosis import (
    Classification,
    Diagnosis,
    DiagnosisRejectedError,
    PossibleProposal,
    RawAnswer,
    RunFacts,
    SettledDiagnosis,
    UnreadCall,
    check_diagnosis,
    fall_back,
    needs_human_review,
    settle_diagnosis,
    with_possible_proposal,
)
from payflow_ops_agent.tools.registry import ToolBox, ToolOutcome
from payflow_ops_agent.tools.runbook_tool import SEARCH_RUNBOOKS
from payflow_ops_agent.tools.write_tools import ProposalResult, propose_reversal_tool
from payflow_ops_agent.tracing import TraceRecorder, Usage
from payflow_ops_agent.tracing.recorder import Clock, utc_now

ANSWER_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence"})

# Asked once when a diagnosis that has a next step cites no runbook passage.
RUNBOOK_STEP_REQUEST = (
    "Search the runbooks for the next step and cite it: call search_runbooks with PayFlow's own"
    " terms from what you read, then answer again with that call in your evidence."
)
# Classes whose next step a runbook can't add to: nothing is wrong, or a person investigates.
NO_RUNBOOK_STEP = frozenset({Classification.HEALTHY, Classification.NEEDS_HUMAN_REVIEW})

# PayFlow's definite answers are evidence ("this payment does not exist"). Errors the run made
# itself (a tool it may not use, bad arguments) and unread calls (outage, refused key) are not.
EVIDENCE_ERROR_KINDS = frozenset({"not_found", "payflow_error", "payflow_gap"})


@dataclass(frozen=True)
class RunResult:
    run_id: str
    diagnosis: Diagnosis
    outcome: str
    attempts: int
    tool_calls: int
    model_calls: int
    usage: Usage
    cost_usd: float | None
    trace_path: Path
    note: str | None = None
    possible_proposal: PossibleProposal | None = None


class Agent:
    def __init__(
        self,
        model: Model,
        model_name: str,
        tools: ToolBox,
        limits: Limits,
        trace_dir: Path,
        *,
        allow_proposals: bool = False,
        thinking: Mapping[str, JsonValue] | None = None,
        effort: str | None = None,
        runbook_step_retry: bool = True,
        timer: Callable[[], float] = time.perf_counter,
        clock: Clock = utc_now,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.tools = tools
        self.limits = limits
        self.trace_dir = trace_dir
        self.allow_proposals = allow_proposals
        self.thinking = dict(thinking) if thinking else None
        self.effort = effort
        # Off only to replay a run recorded before the retry existed.
        self.runbook_step_retry = runbook_step_retry
        self.timer = timer
        self.clock = clock

    def request_settings(self) -> dict[str, JsonValue]:
        """What shapes every request besides the conversation; None means the model's default."""
        return {
            "max_tokens": self.limits.max_output_tokens,
            "thinking": self.thinking,
            "effort": self.effort,
        }

    def diagnose(
        self, transaction_id: str, task: str | None = None, *, run_id: str | None = None
    ) -> RunResult:
        """Investigate one payment. `run_id` is for replays, which must reuse the recorded one."""
        with TraceRecorder(self.trace_dir, run_id=run_id, clock=self.clock) as trace:
            trace.run_started(
                transaction_id=transaction_id,
                model=self.model_name,
                allow_proposals=self.allow_proposals,
                limits=self.limits.for_trace(),
                request=self.request_settings(),
            )
            tools = self.tools
            if self.allow_proposals:
                proposal_tool = propose_reversal_tool(trace.run_id)
                tools = tools.with_tools([proposal_tool], allow_writes=True)
            return _Run(self, trace, transaction_id, tools).execute(task)


class _Run:
    def __init__(
        self, agent: Agent, trace: TraceRecorder, transaction_id: str, tools: ToolBox
    ) -> None:
        self.agent = agent
        self.tools = tools
        self.proposal_ids: set[str] = set()
        self.possible_proposals: dict[str, str] = {}
        self.limits = agent.limits
        self.trace = trace
        self.transaction_id = transaction_id
        self.messages: list[dict[str, Any]] = []
        self.tool_calls = 0
        self.refused_calls = 0
        self.evidence_ids: set[str] = set()
        self.unread: list[UnreadCall] = []
        self.runbook_ids: set[str] = set()
        self.runbook_unavailable = False
        self.started = agent.timer()
        # Prompt size of the last call as measured, and text added since, for budget estimates.
        self.measured_prompt: int | None = None
        self.unmeasured_chars = 0

    def execute(self, task: str | None) -> RunResult:
        self.messages.append({"role": "user", "content": task_message(self.transaction_id, task)})
        answer = self.converse()
        if isinstance(answer, Stop):
            return self.give_up(answer.outcome, answer.reason)
        return self.settle(answer)

    def converse(self) -> "str | Stop":
        """Model and tool turns until the model answers, or the reason the run has to stop."""
        while True:
            problem = self.budget_problem()
            if problem:
                return Stop("budget_exhausted", problem)
            try:
                message = self.call_model(allow_tools=self.tool_calls < self.limits.max_tool_calls)
            except BudgetSpentError as exc:
                return Stop("budget_exhausted", str(exc))
            except anthropic.AnthropicError as exc:
                return Stop("model_error", f"the model call failed: {exc}")
            if message.stop_reason == "refusal":
                return Stop("refused", "the model declined to answer")
            if message.stop_reason == "tool_use":
                self.messages.append({"role": "user", "content": self.run_tools(message)})
                continue
            if message.stop_reason in ANSWER_STOP_REASONS:
                return _text(message)
            # pause_turn only comes with server tools, which this agent doesn't use; resending
            # would end the request on an assistant turn, so the run stops instead.
            return Stop("model_error", f"unexpected stop reason {message.stop_reason}")

    def call_model(self, *, allow_tools: bool) -> Message:
        request: dict[str, Any] = {
            "model": self.agent.model_name,
            "max_tokens": self.limits.max_output_tokens,
            "system": system_prompt(self.limits.max_tool_calls, proposals=self.tools.allows_writes),
            "messages": self.messages,
            "tools": self.tools.definitions(),
            "output_config": {"format": {"type": "json_schema", "schema": answer_schema()}},
            "cache_control": {"type": "ephemeral"},
        }
        if self.agent.thinking is not None:
            request["thinking"] = self.agent.thinking
        if self.agent.effort is not None:
            request["output_config"]["effort"] = self.agent.effort
        if not allow_tools:
            request["tool_choice"] = {"type": "none"}
        prompt_estimate = self.estimate_prompt(request)
        allowance = output_allowance(
            model=self.agent.model_name,
            limits=self.limits,
            used=self.trace.usage,
            cost_so_far=self.trace.cost_usd,
            prompt_estimate=prompt_estimate,
        )
        if not allowance.enough:
            raise BudgetSpentError(f"no room for another model call: {allowance.limited_by}")
        request["max_tokens"] = allowance.max_tokens
        started = self.agent.timer()
        message = self.agent.model.create(request)
        usage = _usage(message)
        self.measured_prompt = total_tokens(usage)
        self.unmeasured_chars = 0
        self.trace.model_call(
            step=self.trace.model_calls + 1,
            model=self.agent.model_name,
            stop_reason=message.stop_reason,
            latency_ms=(self.agent.timer() - started) * 1000,
            usage=usage,
            request_id=getattr(message, "_request_id", None),
            max_tokens=allowance.max_tokens,
            prompt_estimate=prompt_estimate,
        )
        self.messages.append({"role": "assistant", "content": message.content})
        return message

    def estimate_prompt(self, request: dict[str, Any]) -> int:
        """An upper estimate of the next prompt: the last call's real prompt and answer, plus a
        conservative count of what was added since."""
        if self.measured_prompt is None:
            return estimate_tokens(len(json.dumps(request, default=str)))
        return self.measured_prompt + estimate_new_tokens(self.unmeasured_chars)

    def run_tools(self, message: Message) -> list[dict[str, Any]]:
        results = []
        for block in message.content:
            if block.type != "tool_use":
                continue
            if self.tool_calls >= self.limits.max_tool_calls:
                self.refused_calls += 1
                text = over_budget_text(block.id, self.limits.max_tool_calls)
                results.append(_tool_result(block.id, text, is_error=True))
            else:
                outcome = self.run_tool(block.id, block.name, block.input)
                text = tool_result_text(block.id, outcome)
                results.append(_tool_result(block.id, text, is_error=not outcome.ok))
            self.unmeasured_chars += len(text)
        return results

    def run_tool(self, tool_call_id: str, name: str, arguments: object) -> ToolOutcome:
        args = arguments if isinstance(arguments, dict) else {}
        started = self.agent.timer()
        outcome = self.tools.run(name, args)
        self.tool_calls += 1
        output = outcome.output
        if isinstance(output, ProposalResult) and output.case_id:
            self.track_proposal(output)
        if outcome.ok or (outcome.error and outcome.error.kind in EVIDENCE_ERROR_KINDS):
            self.evidence_ids.add(tool_call_id)
        if outcome.error and blocks_healthy(name, outcome.error.kind):
            self.unread.append(UnreadCall(tool_call_id, name, outcome.error.kind))
        if name == SEARCH_RUNBOOKS and outcome.ok:
            self.runbook_ids.add(tool_call_id)
        if name == SEARCH_RUNBOOKS and outcome.error and outcome.error.kind == "unavailable":
            self.runbook_unavailable = True
        self.trace.tool_call(
            step=self.trace.model_calls,
            tool_call_id=tool_call_id,
            tool=name,
            arguments=args,
            ok=outcome.ok,
            summary=outcome.summary(),
            error_kind=outcome.error.kind if outcome.error else None,
            latency_ms=(self.agent.timer() - started) * 1000,
        )
        return outcome

    def track_proposal(self, result: ProposalResult) -> None:
        assert result.case_id is not None
        if result.status == "proposed":
            self.proposal_ids.add(result.case_id)
            self.possible_proposals.pop(result.case_id, None)
        elif result.status == "outcome_unknown":
            self.possible_proposals[result.case_id] = result.idempotency_key

    def possible_proposal(self) -> PossibleProposal | None:
        if not self.possible_proposals:
            return None
        case_id = min(self.possible_proposals)
        return PossibleProposal(case_id, self.possible_proposals[case_id])

    def budget_problem(self) -> str | None:
        usage = self.trace.usage
        used = (
            usage.input_tokens
            + usage.output_tokens
            + usage.cache_read_input_tokens
            + usage.cache_creation_input_tokens
        )
        if used >= self.limits.max_total_tokens:
            return f"token budget spent ({used} of {self.limits.max_total_tokens})"
        cost = self.trace.cost_usd
        if cost is not None and cost >= self.limits.max_cost_usd:
            return f"cost budget spent (${cost:.4f} of ${self.limits.max_cost_usd})"
        if self.trace.model_calls >= self.limits.max_model_calls:
            return f"model call limit reached ({self.limits.max_model_calls})"
        return None

    def ask_again(self, feedback: str) -> RawAnswer | None:
        if self.budget_problem():
            return None
        self.messages.append({"role": "user", "content": feedback})
        self.unmeasured_chars += len(feedback)
        try:
            message = self.call_model(allow_tools=False)
        except (BudgetSpentError, anthropic.AnthropicError):
            return None
        return None if message.stop_reason == "refusal" else _text(message)

    def facts(self) -> RunFacts:
        return RunFacts(
            self.transaction_id,
            frozenset(self.evidence_ids),
            frozenset(self.proposal_ids),
            tuple(self.unread),
        )

    def settle(self, first_answer: str) -> RunResult:
        settled = settle_diagnosis(first_answer, self.facts(), self.ask_again)
        if settled.fell_back:
            return self.finish(settled, "fell_back", settled.diagnosis.summary)
        if self.runbook_step_missing(settled.diagnosis):
            settled = self.ask_for_runbook_step(settled)
            if settled.fell_back:
                return self.finish(settled, "fell_back", settled.diagnosis.summary)
        return self.finish(settled, "diagnosed", None)

    def runbook_step_missing(self, diagnosis: Diagnosis) -> bool:
        """Whether to ask once for the runbook's next step: offered, room left, not yet cited."""
        return (
            self.agent.runbook_step_retry
            and SEARCH_RUNBOOKS in self.tools.names
            and diagnosis.classification not in NO_RUNBOOK_STEP
            and not any(item.tool_call_id in self.runbook_ids for item in diagnosis.evidence)
            and not self.runbook_unavailable
            and self.tool_calls < self.limits.max_tool_calls
            and self.budget_problem() is None
        )

    def ask_for_runbook_step(self, settled: SettledDiagnosis) -> SettledDiagnosis:
        """One more turn to search and cite; the answer is taken as it is, never downgraded."""
        self.messages.append({"role": "user", "content": RUNBOOK_STEP_REQUEST})
        self.unmeasured_chars += len(RUNBOOK_STEP_REQUEST)
        answer = self.converse()
        facts = self.facts()
        attempts = settled.attempts + 1
        if not isinstance(answer, Stop):
            try:
                return SettledDiagnosis(
                    check_diagnosis(answer, facts), attempts, settled.rejections
                )
            except DiagnosisRejectedError:
                pass
        # The first answer stands, unless the retry made a proposal it doesn't name.
        try:
            first = check_diagnosis(settled.diagnosis.model_dump(mode="json"), facts)
        except DiagnosisRejectedError as rejection:
            rejections = (*settled.rejections, rejection.feedback())
            return fall_back(facts, rejection, attempts=attempts, rejections=rejections)
        return SettledDiagnosis(first, attempts, settled.rejections)

    def give_up(self, outcome: str, reason: str) -> RunResult:
        proposal = min(self.proposal_ids) if self.proposal_ids else None
        fallback = needs_human_review(
            self.transaction_id, reason, proposal_id=proposal, unread=tuple(self.unread)
        )
        settled = SettledDiagnosis(fallback, attempts=0)
        return self.finish(settled, outcome, reason)

    def finish(self, settled: SettledDiagnosis, outcome: str, note: str | None) -> RunResult:
        if self.refused_calls:
            refused = f"{self.refused_calls} tool call(s) refused over budget"
            note = f"{note}; {refused}" if note else refused
        diagnosis = settled.diagnosis
        possible = self.possible_proposal()
        if possible is not None:
            # Never hidden: whatever the model answered, the reader learns a proposal may exist.
            diagnosis = with_possible_proposal(diagnosis, possible)
            note = f"{note}; {possible.notice()}" if note else possible.notice()
        self.trace.diagnosis(
            classification=diagnosis.classification.value,
            confidence=diagnosis.confidence,
            evidence=[item.tool_call_id for item in diagnosis.evidence],
            attempts=settled.attempts,
            fell_back=outcome != "diagnosed",
        )
        latency_ms = (self.agent.timer() - self.started) * 1000
        self.trace.run_finished(outcome=outcome, latency_ms=latency_ms, note=note)
        return RunResult(
            run_id=self.trace.run_id,
            diagnosis=diagnosis,
            outcome=outcome,
            attempts=settled.attempts,
            tool_calls=self.tool_calls,
            model_calls=self.trace.model_calls,
            usage=self.trace.usage,
            cost_usd=self.trace.cost_usd,
            trace_path=self.trace.path,
            note=note,
            possible_proposal=possible,
        )


@dataclass(frozen=True)
class Stop:
    """Why the conversation ended without an answer."""

    outcome: str
    reason: str


class BudgetSpentError(Exception):
    """Not enough token or cost budget left for the next model call's worst case."""


def _text(message: Message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def _usage(message: Message) -> Usage:
    usage = message.usage
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
    )


def _tool_result(tool_call_id: str, text: str, *, is_error: bool) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": tool_call_id,
        "content": text,
        "is_error": is_error,
    }
