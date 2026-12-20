"""Every connection of the running stack, with no Anthropic key (tests/smoke/README.md).

A scripted model (fake_model.py) stands in for the Messages API wherever a model is needed. Writes
go only to the stack's own throwaway databases.
"""

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from mcp import Client, StdioServerParameters, types
from pydantic import SecretStr

from payflow_ops_agent.evals.golden import Scenario, load_golden
from payflow_ops_agent.payflow_client import (
    PayFlowAuthError,
    PayFlowClient,
    PayFlowClientError,
    PayFlowNotFoundError,
    RetryPolicy,
)
from payflow_ops_agent.retrieval.embedder import SentenceTransformerEmbedder
from payflow_ops_agent.retrieval.search import RunbookSearcher
from payflow_ops_agent.retrieval.store import RunbookStore
from payflow_ops_agent.tools.payflow_api import PayFlowApi
from payflow_ops_agent.tools.read_tools import READ_TOOLS
from payflow_ops_agent.tools.registry import ToolBox, ToolOutcome
from payflow_ops_agent.tools.runbook_tool import MAX_K, search_runbooks_tool
from payflow_ops_agent.tools.write_tools import (
    ProposalResult,
    idempotency_key,
    propose_reversal_tool,
)

from .conftest import Stack
from .fake_model import FakeModel

REPO = Path(__file__).parent.parent.parent
GOLDEN = load_golden(REPO / "evals" / "golden.yaml")
DOCS_COMMIT = "75067db"
MODEL = "claude-sonnet-5-5"
DUMMY_MODEL_KEY = "smoke-dummy-not-a-key"
CLI = "import sys; from payflow_ops_agent.cli import main; sys.exit(main(sys.argv[1:]))"
TRACES: list[Path] = []


def api_for(base_url: str, key: str, *, timeout: float = 10.0, retries: int = 1) -> PayFlowApi:
    client = PayFlowClient(
        base_url, SecretStr(key), timeout_seconds=timeout, retry=RetryPolicy(max_retries=retries)
    )
    return PayFlowApi(client)


def in_world(world: str) -> list[Scenario]:
    return [s for s in GOLDEN.scenarios if s.world == world]


def payment_of(api: PayFlowApi, scenario: Scenario) -> tuple[str, Decimal]:
    found = api.find_payment(
        merchant_id=scenario.lookup.merchant_id,
        merchant_reference=scenario.lookup.merchant_reference,
    )
    return found.id, found.amount


def proposal(outcome: ToolOutcome) -> ProposalResult:
    assert isinstance(outcome.output, ProposalResult), outcome.summary()
    return outcome.output


def read_calls(payment: str, amount: Decimal) -> list[tuple[str, dict[str, Any]]]:
    return [
        ("get_transaction", {"transaction_id": payment}),
        ("get_ledger_entries", {"transaction_id": payment}),
        ("get_outbox_events", {"transaction_id": payment}),
        ("get_webhook_deliveries", {"transaction_id": payment}),
        ("get_reconciliation_status", {"transaction_id": payment}),
        ("find_statement_lines", {"amount": str(amount)}),
    ]


def run_cli(
    args: list[str], tmp: Path, stack: Stack, timeout: float = 120.0, /, **env: str
) -> subprocess.CompletedProcess[str]:
    """The CLI as a person runs it, in an empty folder (no .env) with a throwaway HOME."""
    traces = tmp / "traces"
    TRACES.append(traces)
    base = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp),
        "PAYFLOW_BASE_URL": stack.dev_payflow,
        "PAYFLOW_API_KEY": stack.agent_key,
        "ANTHROPIC_API_KEY": DUMMY_MODEL_KEY,
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{stack.fake_model_port}",
        "ANTHROPIC_MODEL": MODEL,
        "TRACE_DIR": str(traces),
        "PAYFLOW_TIMEOUT_SECONDS": "5",
    }
    merged = {**base, **env}
    for name, value in env.items():
        if value == "":
            merged.pop(name)
    return subprocess.run(
        [sys.executable, "-c", CLI, *args],
        cwd=tmp,
        env=merged,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# (1) services


@pytest.mark.parametrize("world", ["dev", "seeded"])
def test_payflow_is_up(stack: Stack, world: str) -> None:
    health = httpx.get(f"{stack.payflow(world)}/actuator/health", timeout=5).json()
    assert health["status"] == "UP"


def test_agent_api_is_up(stack: Stack) -> None:
    assert httpx.get(f"{stack.dev_api}/healthz", timeout=5).json()["status"] == "ok"


# (2) every read tool for every golden case


@pytest.mark.parametrize("world", ["dev", "seeded"])
def test_every_read_tool_for_every_golden_case(stack: Stack, world: str) -> None:
    api = api_for(stack.payflow(world), stack.agent_key)
    toolbox = ToolBox(api, READ_TOOLS)
    failures = []
    for scenario in in_world(world):
        payment, amount = payment_of(api, scenario)
        for name, arguments in read_calls(payment, amount):
            outcome = toolbox.run(name, arguments)
            if not outcome.ok:
                failures.append(f"{scenario.id} {name}: {outcome.summary()}")
    assert not failures, "\n".join(failures)
    assert len(in_world(world)) == {"dev": 7, "seeded": 16}[world]


def test_a_call_outside_the_agent_allowlist_is_403(stack: Stack) -> None:
    api = api_for(stack.dev_payflow, stack.agent_key)
    payment, _ = payment_of(api, in_world("dev")[0])
    client = PayFlowClient(stack.dev_payflow, SecretStr(stack.agent_key))
    with pytest.raises(PayFlowAuthError) as refused:
        client.get(f"/api/refunds/payment-intents/{payment}")
    assert refused.value.status == 403
    assert stack.agent_key not in str(refused.value)


# (3) propose_reversal against live PayFlow (the dev world's throwaway database)


def test_propose_reversal_answers(stack: Stack) -> None:
    api = api_for(stack.dev_payflow, stack.agent_key)
    held, _ = payment_of(api, next(s for s in in_world("dev") if s.id == "dev-unknown-outcome"))
    healthy, _ = payment_of(api, next(s for s in in_world("dev") if s.id == "dev-healthy-settled"))
    tools = ToolBox(api, [*READ_TOOLS, propose_reversal_tool("smoke")], allow_writes=True)
    note = "Smoke test: the provider contradicted the capture."
    reason = {"reason": note}

    first = tools.run("propose_reversal", {"transaction_id": held, **reason})
    assert first.ok
    assert first.output is not None
    assert proposal(first).status in ("proposed", "already_proposed")
    again = tools.run("propose_reversal", {"transaction_id": held, **reason})
    assert again.output is not None
    assert proposal(again).status == "already_proposed"
    assert proposal(again).posted is False

    # A replay must repeat the same note: PayFlow answers 422 to a reused key with another body.
    replay = api.request_reversal(held, note=note, idempotency_key=idempotency_key("smoke", held))
    assert (replay.status, replay.replayed) == (202, True)
    with pytest.raises(PayFlowClientError) as conflict:
        api.request_reversal(held, note="again", idempotency_key=f"smoke-{uuid.uuid4()}")
    assert conflict.value.code == "REVERSAL_ALREADY_PROPOSED"
    with pytest.raises(PayFlowClientError) as not_held:
        api.request_reversal(healthy, note="not held", idempotency_key=f"smoke-{uuid.uuid4()}")
    assert not_held.value.code == "REVERSAL_NOT_APPLICABLE"
    with pytest.raises(PayFlowNotFoundError):
        api.request_reversal(str(uuid.uuid4()), note="x", idempotency_key=f"smoke-{uuid.uuid4()}")

    healthy_try = tools.run("propose_reversal", {"transaction_id": healthy, **reason})
    assert healthy_try.output is not None
    assert proposal(healthy_try).status == "not_eligible"
    without_flag = ToolBox(api, READ_TOOLS).run(
        "propose_reversal", {"transaction_id": held, **reason}
    )
    assert without_flag.error is not None
    assert without_flag.error.kind == "not_allowed"


# (4) runbook index and search


def test_runbooks_index_and_every_golden_citation_is_found(stack: Stack, tmp_path: Path) -> None:
    indexed = run_cli(
        ["index-runbooks", "--docs-dir", str(stack.docs_dir.resolve()), "--commit", DOCS_COMMIT],
        tmp_path,
        stack,
        600,  # seconds: embeds 374 chunks on the CPU; a busy machine needs minutes
        RUNBOOK_DATABASE_URL=stack.runbook_db,
    )
    assert indexed.returncode == 0, indexed.stderr
    assert "indexed 374 chunks from 39 documents" in indexed.stdout
    searcher = RunbookSearcher(
        SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"),
        RunbookStore(stack.runbook_db),
        DOCS_COMMIT,
    )
    missing = []
    for scenario in GOLDEN.scenarios:
        citation = scenario.expect.runbook_citation
        if citation is None:
            continue
        for entry in citation.any_of:
            heading = entry.partition("#")[2]
            # The most the tool lets the model ask for. A bare alert heading ranks low (finding in
            # checks.md, S-STRESS-E2E): PayflowLedgerInvariantViolated comes back 8th of 8.
            passages = searcher.search(heading, MAX_K)
            if not any(citation.matches(p.path, p.heading_path) for p in passages):
                missing.append(f"{scenario.id}: {entry}")
    assert not missing, "\n".join(missing)


# (5) MCP over stdio


def mcp_session(
    stack: Stack, tmp: Path, *flags: str
) -> tuple[list[str], list[dict[str, Any]], Path]:
    traces = tmp / "traces"
    TRACES.append(traces)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp),
        "PAYFLOW_BASE_URL": stack.dev_payflow,
        "PAYFLOW_API_KEY": stack.agent_key,
        "TRACE_DIR": str(traces),
    }
    server = StdioServerParameters(
        command=sys.executable, args=["-c", CLI, "mcp", *flags], env=env, cwd=tmp
    )
    api = api_for(stack.dev_payflow, stack.agent_key)
    payment, amount = payment_of(api, in_world("dev")[0])
    calls = read_calls(payment, amount)

    async def session() -> tuple[list[str], list[dict[str, Any]]]:
        async with Client(server) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            results = []
            for name, arguments in [*calls, *calls[:3]]:
                result = await client.call_tool(name, arguments)
                [content] = result.content
                assert isinstance(content, types.TextContent)
                results.append(json.loads(content.text))
            return names, results

    names, results = anyio.run(session)
    return names, results, traces


def test_mcp_lists_runs_limits_and_traces(stack: Stack, tmp_path: Path) -> None:
    names, results, traces = mcp_session(stack, tmp_path, "--max-tool-calls", "6")
    assert "propose_reversal" not in names
    assert {name for name, _ in read_calls("x", Decimal(1))} <= set(names)
    assert all(result["ok"] for result in results[:6]), results[:6]
    assert [r["result"]["error"]["kind"] for r in results[6:]] == ["over_budget"] * 3
    [trace] = (traces / "mcp").glob("mcp-*.jsonl")
    assert trace.read_text().count('"type":"tool_call"') == 9


def test_mcp_lists_propose_reversal_only_with_the_flag(stack: Stack, tmp_path: Path) -> None:
    names, _, _ = mcp_session(stack, tmp_path, "--allow-proposals")
    assert "propose_reversal" in names


# (6) the API in its container, end to end with the scripted model


def test_api_refuses_before_it_reads_the_body(stack: Stack) -> None:
    url = f"{stack.dev_api}/diagnoses"
    assert httpx.post(url, json={"x": 1}, timeout=10).status_code == 401
    wrong = httpx.post(url, json={"x": 1}, headers={"X-API-Key": "wrong-key-xxxxxxxx"}, timeout=10)
    assert wrong.status_code == 401
    headers = {"X-API-Key": stack.api_key}
    payment = str(uuid.uuid4())
    proposals = httpx.post(
        url, json={"transaction_id": payment, "allow_proposals": True}, headers=headers, timeout=10
    )
    assert proposals.status_code == 403
    malformed = httpx.post(url, json={"transaction_id": "nope"}, headers=headers, timeout=10)
    assert malformed.status_code == 422
    for answer in (wrong, proposals, malformed):
        assert stack.api_key not in answer.text
        assert "Traceback" not in answer.text


def test_api_diagnoses_a_payment_end_to_end(stack: Stack, fake_model: FakeModel) -> None:
    api = api_for(stack.dev_payflow, stack.agent_key)
    payment, _ = payment_of(api, in_world("dev")[0])
    before = len(fake_model.requests)
    answer = httpx.post(
        f"{stack.dev_api}/diagnoses",
        json={"transaction_id": payment},
        headers={"X-API-Key": stack.api_key},
        timeout=60,
    )
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["diagnosis"]["classification"] == "healthy"
    assert body["run"]["outcome"] == "diagnosed"
    assert [e["tool_call_id"] for e in body["diagnosis"]["evidence"]] == ["toolu_smoke_1"]
    assert len(fake_model.requests) - before == 2


# (7) the CLI, end to end with the scripted model


def test_cli_diagnoses_and_shows_its_trace(
    stack: Stack, fake_model: FakeModel, tmp_path: Path
) -> None:
    api = api_for(stack.dev_payflow, stack.agent_key)
    payment, _ = payment_of(api, in_world("dev")[0])
    done = run_cli(["diagnose", payment, "--json"], tmp_path, stack)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["diagnosis"]["evidence"][0]["tool_call_id"] == "toolu_smoke_1"
    shown = run_cli(["trace", "show", result["run"]["trace"]], tmp_path, stack)
    assert shown.returncode == 0
    assert "get_transaction" in shown.stdout


@pytest.mark.xfail(
    strict=True,
    reason="FIX-NO-MODEL-KEY: with no key the CLI runs, the SDK fails at the first call, exit 1",
)
def test_cli_without_a_model_key_exits_2(stack: Stack, tmp_path: Path) -> None:
    done = run_cli(["diagnose", str(uuid.uuid4())], tmp_path, stack, ANTHROPIC_API_KEY="")
    assert done.returncode == 2
    assert "ANTHROPIC_API_KEY" in done.stderr


# (8) faults


class _SlowPayFlow(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        time.sleep(3)
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


@pytest.mark.xfail(
    strict=True,
    reason="FIX-EVIDENCE-ON-OUTAGE: a failed PayFlow call counts as evidence, so `healthy` passes",
)
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param({"PAYFLOW_BASE_URL": "http://127.0.0.1:9"}, id="unavailable"),
        pytest.param({"PAYFLOW_API_KEY": "smoke-wrong-payflow-key"}, id="auth_error"),
    ],
)
def test_a_failed_payflow_call_ends_with_a_person_not_a_verdict(
    stack: Stack, fake_model: FakeModel, tmp_path: Path, failure: dict[str, str]
) -> None:
    """The scripted model answers `healthy` citing a call that failed; that must not stand."""
    done = run_cli(
        ["diagnose", str(uuid.uuid4()), "--json"],
        tmp_path,
        stack,
        **{"PAYFLOW_MAX_RETRIES": "1", **failure},
    )
    assert done.returncode == 1, done.stdout
    assert json.loads(done.stdout)["diagnosis"]["classification"] == "needs_human_review"


def test_payflow_slow_times_out_with_backoff(stack: Stack) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowPayFlow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        api = api_for(f"http://127.0.0.1:{server.server_address[1]}", "k", timeout=1, retries=2)
        started = time.monotonic()
        outcome = ToolBox(api, READ_TOOLS).run(
            "get_transaction", {"transaction_id": str(uuid.uuid4())}
        )
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    assert outcome.error is not None
    assert "no response in time" in outcome.error.message
    assert elapsed >= 3.0, f"three attempts of 1 s each, took {elapsed:.1f} s"


def test_runbook_db_down_is_unavailable_not_a_crash(stack: Stack) -> None:
    searcher = RunbookSearcher(
        SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"),
        RunbookStore("postgresql://ops_agent:ops_agent@127.0.0.1:9/ops_agent"),
        DOCS_COMMIT,
    )
    api = api_for(stack.dev_payflow, stack.agent_key)
    outcome = ToolBox(api, [search_runbooks_tool(searcher)]).run(
        "search_runbooks", {"query": "provider call stuck"}
    )
    assert outcome.error is not None
    assert outcome.error.kind == "unavailable"


def test_a_wrong_payflow_key_is_an_auth_error_that_hides_the_key(stack: Stack) -> None:
    api = api_for(stack.dev_payflow, "wrong-agent-key-123456")
    outcome = ToolBox(api, READ_TOOLS).run("get_transaction", {"transaction_id": str(uuid.uuid4())})
    assert outcome.error is not None
    assert "401" in outcome.error.message
    assert "wrong-agent-key-123456" not in outcome.error.message


# (9) light concurrent load


def test_concurrent_diagnoses_and_tool_calls(stack: Stack, fake_model: FakeModel) -> None:
    api = api_for(stack.dev_payflow, stack.agent_key)
    payments = [payment_of(api, s)[0] for s in in_world("dev")]

    def diagnose(payment: str) -> int:
        answer = httpx.post(
            f"{stack.dev_api}/diagnoses",
            json={"transaction_id": payment},
            headers={"X-API-Key": stack.api_key},
            timeout=120,
        )
        return answer.status_code

    def read(payment: str) -> ToolOutcome:
        return ToolBox(api, READ_TOOLS).run("get_transaction", {"transaction_id": payment})

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(diagnose, payments + payments[:1]))
        outcomes = list(pool.map(read, payments * 5))
    assert statuses == [200] * 8
    assert all(outcome.ok for outcome in outcomes)
    assert httpx.get(f"{stack.dev_api}/healthz", timeout=5).status_code == 200


# (10) secrets in traces: runs last (file order) and scans what the runs above wrote


def test_no_trace_holds_a_secret(stack: Stack) -> None:
    texts = [p.read_text() for root in TRACES for p in root.rglob("*.jsonl")]
    for container in stack.containers:
        dumped = subprocess.run(
            [
                "docker",
                "exec",
                container,
                "sh",
                "-c",
                "cat /app/traces/*.jsonl 2>/dev/null || true",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        texts.append(dumped.stdout)
    assert texts, "no traces were written"
    secrets = [stack.agent_key, stack.api_key, DUMMY_MODEL_KEY, "pf_o_", "pf_a_", "pf_m_", "sk-ant"]
    leaks = [s[:6] + "…" for s in secrets for text in texts if s in text]
    assert not leaks, f"secrets in traces: {sorted(set(leaks))}"
