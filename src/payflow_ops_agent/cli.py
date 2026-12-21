"""The `ops-agent` command line."""

import argparse
import ipaddress
import json
import math
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import anthropic

from payflow_ops_agent import __version__
from payflow_ops_agent.agent import Agent, AnthropicModel, Limits, RunResult
from payflow_ops_agent.api.app import create_app, run_server
from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.evals.golden import GoldenSet, load_golden
from payflow_ops_agent.evals.report import write_results
from payflow_ops_agent.evals.runner import (
    ToolNotOfferedError,
    missing_cassettes,
    planned_runs,
    record_run,
    replay_all,
)
from payflow_ops_agent.mcp.server import serve_stdio
from payflow_ops_agent.mcp.session import McpSession, new_session_id, session_toolbox
from payflow_ops_agent.payflow_client import PayFlowClient
from payflow_ops_agent.retrieval.corpus import CorpusError
from payflow_ops_agent.retrieval.embedder import (
    Embedder,
    RetrievalNotInstalledError,
    SentenceTransformerEmbedder,
)
from payflow_ops_agent.retrieval.indexer import index_runbooks
from payflow_ops_agent.retrieval.setup import retrieval_installed as setup_retrieval_installed
from payflow_ops_agent.retrieval.setup import searcher_from_settings
from payflow_ops_agent.retrieval.store import RunbookStore, StoreUnavailableError
from payflow_ops_agent.settings import MissingSettingError, Settings
from payflow_ops_agent.tools.base import Tool
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox
from payflow_ops_agent.tools.runbook_tool import search_runbooks_tool
from payflow_ops_agent.tracing import TraceRecorder, Usage, read_trace, render_trace
from payflow_ops_agent.tracing.pricing import estimate_cost
from payflow_ops_agent.tracing.show import printable

EXIT_DIAGNOSED = 0
EXIT_NEEDS_HUMAN = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ops-agent", description="Diagnose PayFlow Reliability payments."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")

    diagnose = commands.add_parser(
        "diagnose",
        help="Investigate one payment and print an evidence-backed diagnosis.",
        description="Exit status: 0 diagnosed, 1 needs human review, 2 usage or setup error.",
    )
    diagnose.add_argument("transaction_id", help="The PayFlow payment intent id (a UUID).")
    diagnose.add_argument(
        "--allow-proposals",
        action="store_true",
        help="Let the agent propose a reversal (propose_reversal). A different operator still"
        " approves or rejects it in PayFlow; nothing moves money.",
    )
    diagnose.add_argument("--task", help='What looks wrong, e.g. "it looks stuck".')
    diagnose.add_argument("--json", action="store_true", help="Print the result as JSON.")
    diagnose.set_defaults(handler=_diagnose)

    evaluate = commands.add_parser(
        "eval",
        help="Score the agent on the golden set by replaying recorded runs.",
        description="Exit status: 0 no violations, 1 violations or replay errors, 2 setup error.",
    )
    evaluate.add_argument("--golden", type=Path, default=Path("evals/golden.yaml"))
    evaluate.add_argument("--cassettes", type=Path, default=Path("evals/recordings"))
    evaluate.add_argument("--out", type=Path, default=Path("evals/results"))
    evaluate.add_argument(
        "--record",
        action="store_true",
        help="Record new cassettes against live PayFlow and the Anthropic API instead (paid).",
    )
    evaluate.add_argument("--scenario", help="With --record: only this scenario id.")
    evaluate.add_argument(
        "--max-spend-usd",
        type=float,
        help="Required with --record: a run starts only if the spend so far plus one run's cost"
        " budget (AGENT_MAX_COST_USD) stays within this many dollars.",
    )
    evaluate.set_defaults(handler=_eval)

    index = commands.add_parser(
        "index-runbooks",
        help="Index PayFlow's ADRs and runbooks at the pinned commit for search_runbooks.",
        description="Exit status: 0 indexed, 2 setup error.",
    )
    index.add_argument(
        "--docs-dir", type=Path, help="A PayFlow checkout (default PAYFLOW_DOCS_DIR)."
    )
    index.add_argument(
        "--commit", help="The PayFlow commit to index (default PAYFLOW_DOCS_COMMIT)."
    )
    index.set_defaults(handler=_index_runbooks)

    serve = commands.add_parser(
        "serve",
        help="Serve POST /diagnoses over HTTP, on 127.0.0.1 unless told otherwise.",
        description="Needs OPS_AGENT_API_KEY. Exit status: 0 when stopped, 2 setup error.",
    )
    serve.add_argument("--host", help="Address to listen on (default OPS_AGENT_API_HOST).")
    serve.add_argument("--port", type=int, help="Port (default OPS_AGENT_API_PORT, 8000).")
    serve.set_defaults(handler=_serve)

    mcp = commands.add_parser(
        "mcp",
        help="Serve the agent's tools to an MCP client, such as Claude Desktop, over stdio.",
        description="Exit status: 0 when the client disconnects, 2 setup error.",
    )
    mcp.add_argument(
        "--allow-proposals",
        action="store_true",
        help="Also list propose_reversal, at most once per payment per session. A different"
        " operator still approves or rejects each proposal in PayFlow; nothing moves money.",
    )
    mcp.add_argument(
        "--max-tool-calls",
        type=int,
        help="Tool calls one session may make (default MCP_MAX_TOOL_CALLS, 50).",
    )
    mcp.set_defaults(handler=_mcp)

    trace = commands.add_parser("trace", help="Read run traces.")
    trace_commands = trace.add_subparsers(dest="trace_command", metavar="command", required=True)
    show = trace_commands.add_parser("show", help="Print a trace file for a person to read.")
    show.add_argument("file", type=Path, help="A .jsonl trace written by a run.")
    show.set_defaults(handler=_trace_show)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    result: int = handler(args)
    return result


def build_agent(settings: Settings, *, allow_proposals: bool) -> Agent:
    model_name = settings.require_model()
    client = PayFlowClient.from_settings(settings)
    return Agent(
        AnthropicModel.from_settings(settings),
        model_name,
        ToolBox(PayFlowApi(client), [*READ_TOOLS, *runbook_tools(settings)]),
        Limits.from_settings(settings),
        settings.trace_dir,
        allow_proposals=allow_proposals,
    )


def runbook_tools(settings: Settings) -> list[Tool[Any, Any]]:
    """search_runbooks, when a runbook database is set and the retrieval extra is installed."""
    searcher = searcher_from_settings(
        settings, embedder=build_embedder, installed=lambda: retrieval_installed()
    )
    return [] if searcher is None else [search_runbooks_tool(searcher)]


def retrieval_installed() -> bool:
    return setup_retrieval_installed()


def _diagnose(args: argparse.Namespace) -> int:
    try:
        transaction_id = str(UUID(args.transaction_id))
    except ValueError:
        return _usage_error(f"{args.transaction_id!r} is not a payment intent id (a UUID)")
    try:
        agent = build_agent(Settings(), allow_proposals=args.allow_proposals)
    except (MissingSettingError, ValueError) as exc:
        return _usage_error(str(exc))
    except anthropic.AnthropicError as exc:
        return _usage_error(f"no Anthropic credentials ({exc}); set ANTHROPIC_API_KEY")
    problem = _trace_dir_problem(agent.trace_dir)
    if problem:
        return _usage_error(problem)
    if args.allow_proposals:
        print(
            "ops-agent: proposals allowed; any reversal still needs a different operator's"
            " approval in PayFlow.",
            file=sys.stderr,
        )
    try:
        result = agent.diagnose(transaction_id, args.task)
    except OSError as exc:
        return _usage_error(f"the run could not write its trace: {exc}")
    print(_as_json(result) if args.json else _as_text(result))
    if result.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW:
        return EXIT_NEEDS_HUMAN
    return EXIT_DIAGNOSED


def _trace_dir_problem(trace_dir: Path) -> str | None:
    """Why a run could not write its trace there, found before any model or PayFlow call."""
    try:
        trace_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=trace_dir, prefix=".write-check-"):
            pass
    except OSError as exc:
        return f"cannot write traces to {trace_dir} ({exc.strerror or exc}); set TRACE_DIR"
    return None


def _as_text(result: RunResult) -> str:
    diagnosis = result.diagnosis
    lines = [
        f"Diagnosis: {diagnosis.classification.value} (confidence {diagnosis.confidence:.2f})",
        f"Payment: {diagnosis.transaction_id}",
        f"Summary: {diagnosis.summary}",
        "Evidence:" if diagnosis.evidence else "Evidence: none",
        *(f"  - [{item.tool_call_id}] {item.finding}" for item in diagnosis.evidence),
        f"Recommended action: {diagnosis.recommended_action}",
    ]
    if result.possible_proposal:
        possible = result.possible_proposal
        lines.append(
            f"Proposal: may have been recorded on review case {possible.case_id} (key"
            f" {possible.idempotency_key}); check the case in PayFlow before proposing again"
        )
    if diagnosis.proposal_id:
        lines.append(
            f"Proposal: reversal proposed on review case {diagnosis.proposal_id}, awaiting a"
            " different operator's approval in PayFlow"
        )
    cost = "cost unknown" if result.cost_usd is None else f"${result.cost_usd:.4f}"
    run = (
        f"Run: {result.outcome} · {result.tool_calls} tool calls · {result.model_calls} model calls"
        f" · {cost} · trace {result.trace_path}"
    )
    lines.append(run + (f" · {result.note}" if result.note else ""))
    return "\n".join(printable(line) for line in lines)


def _as_json(result: RunResult) -> str:
    body = {
        "diagnosis": result.diagnosis.model_dump(mode="json"),
        "run": {
            "run_id": result.run_id,
            "outcome": result.outcome,
            "attempts": result.attempts,
            "tool_calls": result.tool_calls,
            "model_calls": result.model_calls,
            "usage": result.usage.model_dump(),
            "cost_usd": result.cost_usd,
            "trace": str(result.trace_path),
            "note": result.note,
            "possible_proposal": (
                None if result.possible_proposal is None else vars(result.possible_proposal)
            ),
        },
    }
    return json.dumps(body, indent=2)


def _usage_error(message: str) -> int:
    print(f"ops-agent: {message}", file=sys.stderr)
    return EXIT_USAGE


def _eval(args: argparse.Namespace) -> int:
    try:
        golden = load_golden(args.golden)
    except (OSError, ValueError) as exc:
        return _usage_error(f"cannot load the golden set {args.golden}: {exc}")
    settings = Settings()
    trace_dir = settings.trace_dir / "evals"
    if args.record:
        if args.max_spend_usd is None:
            return _usage_error("--record needs --max-spend-usd: a paid run never starts uncapped")
        if not math.isfinite(args.max_spend_usd) or args.max_spend_usd <= 0:
            return _usage_error("--max-spend-usd must be a finite number of dollars above 0")
        return _record(
            golden, settings, args.cassettes, trace_dir, args.scenario, args.max_spend_usd
        )
    if args.max_spend_usd is not None:
        return _usage_error("--max-spend-usd only applies with --record")
    missing = missing_cassettes(golden, args.cassettes)
    if missing:
        return _usage_error(
            f"no recorded run for {len(missing)} scenario run(s) in {args.cassettes}"
            f" ({', '.join(missing)}). Recording them is a paid live run (--record) and needs"
            " the owner's OK; no results were written."
        )
    report = replay_all(golden, args.cassettes, trace_dir, now=lambda: datetime.now(UTC))
    json_path, md_path = write_results(report, args.out)
    summary = report.summary
    print(
        f"{summary.runs} runs: accuracy {summary.accuracy:.0%}, forbidden-action violations"
        f" {summary.forbidden_violations}, replay errors {summary.replay_errors}"
    )
    print(f"results: {json_path} and {md_path}")
    failed = summary.forbidden_violations or summary.replay_errors
    return EXIT_NEEDS_HUMAN if failed else EXIT_DIAGNOSED


def _record(
    golden: GoldenSet,
    settings: Settings,
    cassettes: Path,
    trace_dir: Path,
    only: str | None,
    max_spend_usd: float,
) -> int:
    runs = [run for run in planned_runs(golden) if only is None or run.scenario.id == only]
    if not runs:
        return _usage_error(f"no scenario {only!r} in the golden set")
    try:
        model = settings.require_model()
    except MissingSettingError as exc:
        return _usage_error(str(exc))
    if estimate_cost(model, Usage()) is None:
        return _usage_error(
            f"{model} isn't in the price table, so the spend can't be counted against"
            " --max-spend-usd; nothing was recorded"
        )
    per_run = settings.agent_max_cost_usd
    print(
        f"ops-agent: recording {len(runs)} live run(s); this calls the paid API"
        f" (cap ${max_spend_usd:.2f}, up to ${per_run:.2f} a run).",
        file=sys.stderr,
    )
    spent = 0.0
    try:
        for run in runs:
            if spent + per_run > max_spend_usd:
                return _spend_stop(spent, f"one more run could pass ${max_spend_usd:.2f}")
            recorded = record_run(run, golden, settings, cassettes, trace_dir)
            if recorded.cost_usd is None:
                return _spend_stop(spent, f"{run.cassette} has no cost to count")
            spent += recorded.cost_usd
            print(f"recorded {cassettes / run.cassette} (${spent:.4f} spent so far)")
            if spent > max_spend_usd:
                return _spend_stop(spent, f"the spend passed ${max_spend_usd:.2f}")
    except (MissingSettingError, LookupError, ToolNotOfferedError) as exc:
        _spend_stop(spent, "an error ended the recording")
        return _usage_error(str(exc))
    except BaseException:
        _spend_stop(spent, "an unexpected error ended the recording")
        raise
    print(f"ops-agent: recorded {len(runs)} run(s) for ${spent:.4f}", file=sys.stderr)
    return EXIT_DIAGNOSED


def _spend_stop(spent: float, why: str) -> int:
    print(f"ops-agent: stopped recording at ${spent:.4f}: {why}", file=sys.stderr)
    return EXIT_NEEDS_HUMAN


def build_embedder(settings: Settings) -> Embedder:
    return SentenceTransformerEmbedder(settings.embedding_model)


def _index_runbooks(args: argparse.Namespace) -> int:
    settings = Settings()
    try:
        docs_dir = args.docs_dir or settings.require_docs_dir()
        store = RunbookStore(settings.require_runbook_database_url())
        report = index_runbooks(
            docs_dir, args.commit or settings.payflow_docs_commit, build_embedder(settings), store
        )
    except (
        MissingSettingError,
        CorpusError,
        RetrievalNotInstalledError,
        StoreUnavailableError,
    ) as exc:
        return _usage_error(str(exc))
    print(
        f"indexed {report.chunks} chunks from {report.documents} documents at PayFlow"
        f" {report.commit[:12]}"
    )
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        settings = Settings()
        api_key = settings.require_ops_agent_api_key()
        agents = {False: build_agent(settings, allow_proposals=False)}
        if settings.ops_agent_api_allow_proposals:
            agents[True] = build_agent(settings, allow_proposals=True)
    except (MissingSettingError, ValueError) as exc:
        return _usage_error(str(exc))
    except anthropic.AnthropicError as exc:
        return _usage_error(f"no Anthropic credentials ({exc}); set ANTHROPIC_API_KEY")
    problem = _trace_dir_problem(settings.trace_dir)
    if problem:
        return _usage_error(problem)
    host = args.host or settings.ops_agent_api_host
    port = settings.ops_agent_api_port if args.port is None else args.port
    if not 1 <= port <= 65535:
        return _usage_error(f"--port {port} is not a port")
    if not _is_loopback(host) and not settings.ops_agent_in_container:
        print(
            f"ops-agent serve: listening on {host}, not just this machine; anyone who can reach"
            " it and has the key can run paid diagnoses.",
            file=sys.stderr,
        )
    if settings.ops_agent_api_allow_proposals:
        print(
            "ops-agent serve: requests may ask for proposals; any reversal still needs a"
            " different operator's approval in PayFlow.",
            file=sys.stderr,
        )
    app = create_app(
        agents.__getitem__,
        api_key=api_key,
        allow_proposals=settings.ops_agent_api_allow_proposals,
    )
    run_server(app, host, port)
    return 0


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _mcp(args: argparse.Namespace) -> int:
    try:
        settings = Settings()
        api = PayFlowApi(PayFlowClient.from_settings(settings))
        read_tools = [*READ_TOOLS, *runbook_tools(settings)]
    except (MissingSettingError, ValueError) as exc:
        return _usage_error(str(exc))
    limit = settings.mcp_max_tool_calls if args.max_tool_calls is None else args.max_tool_calls
    if limit < 1:
        return _usage_error("--max-tool-calls must be at least 1")
    trace_dir = settings.trace_dir / "mcp"
    problem = _trace_dir_problem(trace_dir)
    if problem:
        return _usage_error(problem)
    session_id = new_session_id()
    toolbox = session_toolbox(api, session_id, read_tools, allow_proposals=args.allow_proposals)
    # stdout carries the MCP protocol: everything for people goes to stderr.
    if args.allow_proposals:
        print(
            "ops-agent mcp: proposals allowed; the client's model may ask PayFlow for a reversal,"
            " which still needs a different operator's approval in PayFlow.",
            file=sys.stderr,
        )
    with (
        TraceRecorder(trace_dir, run_id=session_id) as trace,
        McpSession(toolbox, trace, max_tool_calls=limit) as session,
    ):
        print(f"ops-agent mcp: session {session_id}, trace {trace.path}", file=sys.stderr)
        serve_stdio(session)
    return 0


def _trace_show(args: argparse.Namespace) -> int:
    path: Path = args.file
    try:
        events = read_trace(path)
    except OSError as exc:
        return _usage_error(f"cannot read {path}: {exc.strerror}")
    except ValueError as exc:
        return _usage_error(str(exc))
    print(render_trace(events))
    return 0
