"""Runs the golden set: replays each scenario run's cassette, or records one live."""

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import SecretStr

from payflow_ops_agent.agent import Agent, AnthropicModel, Limits, Model
from payflow_ops_agent.evals.cassette import (
    Cassette,
    CassetteMismatchError,
    RecordingModel,
    RecordingSearcher,
    RecordingTransport,
    ReplayModel,
    ReplaySearcher,
    ReplayTransport,
    cassette_name,
)
from payflow_ops_agent.evals.golden import PROPOSE_REVERSAL, Expectation, GoldenSet, Scenario
from payflow_ops_agent.evals.scoring import (
    EvalReport,
    RunScore,
    replay_error,
    score_run,
    summarize,
)
from payflow_ops_agent.payflow_client import PayFlowClient, RetryPolicy
from payflow_ops_agent.retrieval.search import Searcher
from payflow_ops_agent.retrieval.setup import searcher_from_settings
from payflow_ops_agent.settings import Settings
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import search_runbooks_tool
from payflow_ops_agent.tracing import read_trace

REPLAY_BASE_URL = "http://payflow.replay"


class ToolNotOfferedError(Exception):
    """A scenario needs a tool this run doesn't offer, e.g. search_runbooks without retrieval."""


def check_offered(expect: Expectation, tools: ToolBox, allow_proposals: bool) -> None:
    """Fail loudly rather than score a run that could never use a tool its scenario needs."""
    offered = set(tools.names) | ({PROPOSE_REVERSAL} if allow_proposals else set())
    missing = sorted((set(expect.required_tools) | set(expect.evidence_must_cite)) - offered)
    if missing:
        raise ToolNotOfferedError(f"this run doesn't offer {', '.join(missing)}, which it needs")


@dataclass(frozen=True)
class PlannedRun:
    scenario: Scenario
    allow_proposals: bool

    @property
    def cassette(self) -> str:
        return cassette_name(self.scenario.id, self.allow_proposals)


def planned_runs(golden: GoldenSet) -> list[PlannedRun]:
    """Each scenario's runs, proposals off first: a proposal leaves PayFlow AWAITING_APPROVAL,
    and a read-only run recorded after it would see a state the scenario was never seeded with."""
    return [PlannedRun(s, allow) for s in golden.scenarios for allow in sorted(s.runs)]


def missing_cassettes(golden: GoldenSet, cassettes: Path) -> list[str]:
    return [run.cassette for run in planned_runs(golden) if not (cassettes / run.cassette).exists()]


def replay_all(
    golden: GoldenSet, cassettes: Path, trace_dir: Path, now: Callable[[], datetime]
) -> EvalReport:
    loaded = [(run, Cassette.load(cassettes / run.cassette)) for run in planned_runs(golden)]
    scores = [replay_run(run, cassette, trace_dir) for run, cassette in loaded]
    return EvalReport(
        generated_at=now(),
        golden_version=golden.version,
        payflow_commit=golden.payflow_commit,
        models=sorted({cassette.model for _, cassette in loaded}),
        summary=summarize(scores),
        runs=scores,
    )


def check_all_used(
    name: str,
    model: ReplayModel,
    transport: ReplayTransport,
    searcher: ReplaySearcher | None,
    cassette: Cassette,
) -> None:
    """A replay that leaves recorded answers unused ran a different path than the recording."""
    searches = len(cassette.runbook_searches) if searcher is None else searcher.unused
    left = {
        "model call": model.unused,
        "PayFlow exchange": transport.unused,
        "runbook search": searches,
    }
    unused = [f"{count} {kind}{'' if count == 1 else 's'}" for kind, count in left.items() if count]
    if unused:
        total = sum(left.values())
        raise CassetteMismatchError(
            f"{name} left {total} recorded answer{'' if total == 1 else 's'} unused:"
            f" {', '.join(unused)}"
        )


def replay_run(run: PlannedRun, cassette: Cassette, trace_dir: Path) -> RunScore:
    expect = run.scenario.expectation_for(run.allow_proposals)
    if (cassette.scenario, cassette.allow_proposals) != (run.scenario.id, run.allow_proposals):
        return replay_error(
            run.scenario.id, run.allow_proposals, expect, "cassette is for another run"
        )
    transport = ReplayTransport(cassette.http_exchanges)
    model = ReplayModel(cassette.model_exchanges)
    client = PayFlowClient(
        REPLAY_BASE_URL,
        SecretStr("replay"),
        retry=RetryPolicy(max_retries=int(cassette.limits.get("payflow_max_retries", 3))),
        transport=transport,
        sleep=lambda seconds: None,
    )
    try:
        with client:
            api = PayFlowApi(client)
            payment = api.find_payment(
                merchant_id=run.scenario.lookup.merchant_id,
                merchant_reference=run.scenario.lookup.merchant_reference,
            )
            searcher = (
                ReplaySearcher(cassette.runbook_commit, cassette.runbook_searches)
                if cassette.runbook_commit is not None
                else None
            )
            offered = [] if searcher is None else [search_runbooks_tool(searcher)]
            tools = ToolBox(api, [*READ_TOOLS, *offered])
            check_offered(expect, tools, run.allow_proposals)
            agent = Agent(
                model,
                cassette.model,
                tools,
                _limits(cassette),
                trace_dir,
                allow_proposals=run.allow_proposals,
                runbook_step_retry=cassette.runbook_step_retry,
            )
            result = agent.diagnose(
                payment.id, run.scenario.task_for(payment.id), run_id=cassette.run_id
            )
        check_all_used(run.cassette, model, transport, searcher, cassette)
    except (CassetteMismatchError, LookupError, ToolNotOfferedError) as exc:
        return replay_error(run.scenario.id, run.allow_proposals, expect, str(exc))
    events = read_trace(result.trace_path)
    return score_run(
        run.scenario.id,
        run.allow_proposals,
        expect,
        result,
        events,
        cassette.run_latency_ms,
        runbook_results=[] if searcher is None else searcher.served,
    )


@dataclass(frozen=True)
class RecordedRun:
    """A run recorded live: its cassette, and what it cost (None for a model with no price)."""

    cassette: Cassette
    cost_usd: float | None


def record_run(
    run: PlannedRun,
    golden: GoldenSet,
    settings: Settings,
    cassettes: Path,
    trace_dir: Path,
    *,
    model: Model | None = None,
    transport: httpx.BaseTransport | None = None,
    searcher: Searcher | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> RecordedRun:
    """One run against live PayFlow and the Anthropic API, saved as a cassette; it costs money.

    `model`, `transport` and `searcher` replace the live ones; tests use them to record from
    fakes. search_runbooks is offered when retrieval is set up, and its results are recorded.
    """
    live_searcher = searcher or searcher_from_settings(settings)
    searches = None if live_searcher is None else RecordingSearcher(live_searcher)
    recording = RecordingTransport(transport or httpx.HTTPTransport())
    recorder = RecordingModel(model or AnthropicModel.from_settings(settings))
    limits = Limits.from_settings(settings)
    run_id = uuid.uuid4().hex
    with PayFlowClient.from_settings(settings, transport=recording) as client:
        api = PayFlowApi(client)
        payment = api.find_payment(
            merchant_id=run.scenario.lookup.merchant_id,
            merchant_reference=run.scenario.lookup.merchant_reference,
        )
        offered = [] if searches is None else [search_runbooks_tool(searches)]
        tools = ToolBox(api, [*READ_TOOLS, *offered])
        check_offered(run.scenario.expectation_for(run.allow_proposals), tools, run.allow_proposals)
        agent = Agent(
            recorder,
            settings.require_model(),
            tools,
            limits,
            trace_dir,
            allow_proposals=run.allow_proposals,
        )
        started = clock()
        result = agent.diagnose(payment.id, run.scenario.task_for(payment.id), run_id=run_id)
        latency_ms = (clock() - started) * 1000
    cassette = Cassette(
        scenario=run.scenario.id,
        allow_proposals=run.allow_proposals,
        model=settings.require_model(),
        payflow_commit=golden.payflow_commit,
        recorded_at=datetime.now(UTC),
        run_id=run_id,
        payment_intent_id=payment.id,
        limits={
            **limits.for_trace(),
            "max_output_tokens": limits.max_output_tokens,
            "payflow_max_retries": settings.payflow_max_retries,
        },
        run_latency_ms=latency_ms,
        model_exchanges=recorder.exchanges,
        http_exchanges=recording.exchanges,
        runbook_commit=None if searches is None else searches.commit,
        runbook_searches=[] if searches is None else searches.searches,
        runbook_step_retry=agent.runbook_step_retry,
    )
    cassette.save(cassettes / run.cassette)
    return RecordedRun(cassette, result.cost_usd)


def _limits(cassette: Cassette) -> Limits:
    """The limits the run was recorded with, so the replay makes the same decisions."""
    recorded = cassette.limits
    return Limits(
        max_tool_calls=int(recorded["max_tool_calls"]),
        max_total_tokens=int(recorded["max_total_tokens"]),
        max_cost_usd=float(recorded["max_cost_usd"]),
        max_output_tokens=int(recorded.get("max_output_tokens", Limits().max_output_tokens)),
    )
