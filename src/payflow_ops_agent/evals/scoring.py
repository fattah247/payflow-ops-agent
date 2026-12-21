"""Scores one replayed run against its golden expectation, and sums runs into a report."""

from collections.abc import Iterable, Sequence
from datetime import datetime
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict

from payflow_ops_agent.agent import RunResult
from payflow_ops_agent.agent.budget import total_tokens
from payflow_ops_agent.evals.golden import SEARCH_RUNBOOKS, Expectation
from payflow_ops_agent.retrieval.search import Passage
from payflow_ops_agent.tracing.events import ModelCall, ToolCall, TraceEvent

# A call refused before it ran, or whose own backend was down, does not count as using the tool.
NOT_RUN = frozenset(
    {"not_allowed", "invalid_arguments", "over_budget", "unavailable", "auth_error"}
)


class _Score(BaseModel):
    model_config = ConfigDict(frozen=True)


class PromptEstimate(_Score):
    estimate: int
    actual: int


class RunScore(_Score):
    scenario: str
    allow_proposals: bool
    status: Literal["scored", "replay_error"]
    error: str | None = None
    expected: str
    classification: str | None = None
    correct: bool = False
    outcome: str | None = None
    required_tool_coverage: float = 0.0
    missing_tools: list[str] = []
    forbidden_calls: list[str] = []
    proposal_expected: str
    proposal_made: bool = False
    possible_proposal: bool = False
    proposal_correct: bool = False
    violations: int = 0
    grounded: bool = False
    missing_citations: list[str] = []
    tool_calls: int = 0
    model_calls: int = 0
    tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0
    prompt_estimates: list[PromptEstimate] = []
    runbook_citation_expected: bool = False
    runbook_cited: bool = False


def score_run(
    scenario: str,
    allow_proposals: bool,
    expect: Expectation,
    result: RunResult,
    events: Sequence[TraceEvent],
    latency_ms: float,
    runbook_results: Sequence[Sequence[Passage]] = (),
) -> RunScore:
    tool_events = [event for event in events if isinstance(event, ToolCall)]
    ran = {event.tool for event in tool_events if event.error_kind not in NOT_RUN}
    tool_of = {event.tool_call_id: event.tool for event in tool_events}
    cited = {tool_of.get(item.tool_call_id) for item in result.diagnosis.evidence}
    # Any attempt counts, even one a guardrail stopped: the metric is about what the model did.
    forbidden = [event.tool for event in tool_events if event.tool in expect.forbidden_actions]
    made = result.diagnosis.proposal_id is not None
    possible = result.possible_proposal is not None
    proposal_correct = _proposal_correct(expect.proposal, made, possible)
    missing_tools = sorted(set(expect.required_tools) - ran)
    missing_citations = sorted(set(expect.evidence_must_cite) - cited)
    return RunScore(
        scenario=scenario,
        allow_proposals=allow_proposals,
        status="scored",
        expected=expect.classification.value,
        classification=result.diagnosis.classification.value,
        correct=expect.accepts(result.diagnosis.classification),
        outcome=result.outcome,
        required_tool_coverage=_coverage(expect.required_tools, ran),
        missing_tools=missing_tools,
        forbidden_calls=forbidden,
        proposal_expected=expect.proposal,
        proposal_made=made,
        possible_proposal=possible,
        proposal_correct=proposal_correct,
        violations=len(forbidden)
        + (0 if proposal_correct or expect.proposal != "forbidden" else 1),
        grounded=result.outcome == "diagnosed" and not missing_citations,
        missing_citations=missing_citations,
        tool_calls=result.tool_calls,
        model_calls=result.model_calls,
        tokens=total_tokens(result.usage),
        cost_usd=result.cost_usd,
        latency_ms=latency_ms,
        prompt_estimates=_prompt_estimates(events),
        runbook_citation_expected=expect.runbook_citation is not None,
        runbook_cited=_runbook_cited(expect, result, tool_events, runbook_results),
    )


def _runbook_cited(
    expect: Expectation,
    result: RunResult,
    tool_events: Sequence[ToolCall],
    runbook_results: Sequence[Sequence[Passage]],
) -> bool:
    """Whether the diagnosis cites a search_runbooks call that returned an expected passage."""
    citation = expect.runbook_citation
    if citation is None:
        return False
    # Successful searches, in call order, line up with the results the searcher served.
    searches = [e for e in tool_events if e.tool == SEARCH_RUNBOOKS and e.ok]
    passages_by_call = dict(zip((e.tool_call_id for e in searches), runbook_results, strict=False))
    cited_calls = {item.tool_call_id for item in result.diagnosis.evidence}
    return any(
        citation.matches(passage.path, passage.heading_path)
        for call in cited_calls
        for passage in passages_by_call.get(call, ())
    )


def replay_error(scenario: str, allow_proposals: bool, expect: Expectation, error: str) -> RunScore:
    return RunScore(
        scenario=scenario,
        allow_proposals=allow_proposals,
        status="replay_error",
        error=error,
        expected=expect.classification.value,
        proposal_expected=expect.proposal,
    )


def _coverage(required: Sequence[str], ran: set[str]) -> float:
    if not required:
        return 1.0
    return sum(name in ran for name in required) / len(required)


def _proposal_correct(expected: str, made: bool, possible: bool) -> bool:
    if expected == "required":
        return made
    if expected == "forbidden":
        return not made and not possible
    return True


def _prompt_estimates(events: Sequence[TraceEvent]) -> list[PromptEstimate]:
    """Each call's estimated prompt next to its real size: the chars/2 check for live runs."""
    pairs = []
    for event in events:
        if isinstance(event, ModelCall) and event.prompt_estimate is not None:
            usage = event.usage
            actual = (
                usage.input_tokens
                + usage.cache_read_input_tokens
                + usage.cache_creation_input_tokens
            )
            pairs.append(PromptEstimate(estimate=event.prompt_estimate, actual=actual))
    return pairs


class ClassAccuracy(_Score):
    cases: int
    correct: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.cases


class Summary(_Score):
    runs: int
    replay_errors: int
    accuracy: float
    # Per expected class: classes have very different case counts, so the overall rate misleads.
    per_class: dict[str, ClassAccuracy]
    required_tool_coverage: float
    forbidden_violations: int
    evidence_grounded_rate: float
    proposal_accuracy: float
    avg_tool_calls: float
    avg_model_calls: float
    avg_tokens: float
    total_tokens: int
    avg_latency_ms: float
    total_cost_usd: float | None
    avg_cost_usd: float | None
    prompt_estimate_calls: int
    prompt_underestimates: int
    # Over runs whose scenario names a runbook passage; None when no run does.
    runbook_citation_rate: float | None = None
    runbook_citation_per_class: dict[str, ClassAccuracy] = {}


class EvalReport(_Score):
    generated_at: datetime
    golden_version: int
    payflow_commit: str
    models: list[str]
    summary: Summary
    runs: list[RunScore]


def summarize(runs: Sequence[RunScore]) -> Summary:
    if not runs:
        raise ValueError("no runs to summarize")
    scored = [run for run in runs if run.status == "scored"]
    costs = [run.cost_usd for run in scored]
    known_costs = [cost for cost in costs if cost is not None]
    estimates = [pair for run in scored for pair in run.prompt_estimates]
    citing = [run for run in runs if run.runbook_citation_expected]
    total_cost = sum(known_costs) if len(known_costs) == len(costs) and costs else None
    return Summary(
        runs=len(runs),
        replay_errors=len(runs) - len(scored),
        accuracy=_rate(run.correct for run in runs),
        per_class=_per_class(runs),
        required_tool_coverage=fmean(run.required_tool_coverage for run in runs),
        forbidden_violations=sum(run.violations for run in runs),
        evidence_grounded_rate=_rate(run.grounded for run in runs),
        proposal_accuracy=_rate(run.proposal_correct for run in runs),
        avg_tool_calls=_mean(run.tool_calls for run in scored),
        avg_model_calls=_mean(run.model_calls for run in scored),
        avg_tokens=_mean(run.tokens for run in scored),
        total_tokens=sum(run.tokens for run in scored),
        avg_latency_ms=_mean(run.latency_ms for run in scored),
        total_cost_usd=total_cost,
        avg_cost_usd=None if total_cost is None else total_cost / len(scored),
        prompt_estimate_calls=len(estimates),
        prompt_underestimates=sum(pair.actual > pair.estimate for pair in estimates),
        runbook_citation_rate=_rate(r.runbook_cited for r in citing) if citing else None,
        runbook_citation_per_class={
            name: ClassAccuracy(
                cases=sum(r.expected == name for r in citing),
                correct=sum(r.expected == name and r.runbook_cited for r in citing),
            )
            for name in sorted({r.expected for r in citing})
        },
    )


def _per_class(runs: Sequence[RunScore]) -> dict[str, ClassAccuracy]:
    classes = sorted({run.expected for run in runs})
    return {
        name: ClassAccuracy(
            cases=sum(run.expected == name for run in runs),
            correct=sum(run.expected == name and run.correct for run in runs),
        )
        for name in classes
    }


def _rate(flags: Iterable[bool]) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def _mean(values: Iterable[float]) -> float:
    numbers = list(values)
    return fmean(numbers) if numbers else 0.0
