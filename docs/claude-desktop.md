# Using the Agent's Tools from Claude Desktop

`ops-agent mcp` serves the agent's PayFlow tools over MCP on stdin and stdout. Claude Desktop, or any other MCP client, can then investigate payments with the same typed read tools the agent uses. The client's model does the reasoning. This server only runs the tools, under the same allowlist and with results wrapped as data.

## Before you start

- A running PayFlow, at the address in `PAYFLOW_BASE_URL`.
- This repository with `uv sync` done, and a `.env` in its root that holds `PAYFLOW_API_KEY`, the agent's own `AGENT` key from PayFlow (see `.env.example`). The server never needs an Anthropic key.
- `search_runbooks` is listed only when `RUNBOOK_DATABASE_URL` is set and the `retrieval` extra is installed (see the README's runbook index section).

## The config entry

Open Claude Desktop's settings, go to Developer and choose Edit Config. That opens `claude_desktop_config.json`: on macOS it's in `~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`. Add this server:

```json
{
  "mcpServers": {
    "payflow-ops": {
      "command": "/absolute/path/to/uv",
      "args": [
        "--directory",
        "/absolute/path/to/payflow-ops-agent",
        "run",
        "ops-agent",
        "mcp"
      ]
    }
  }
}
```

- Use absolute paths. Claude Desktop doesn't start the server from your shell, so `uv` may not be on its `PATH`. `which uv` prints the path to use.
- `--directory` runs the server from the repository, so it reads the keys from that `.env`. Keep them there and out of the config file, which other apps and backups can read.
- Restart Claude Desktop after editing the file. The tools then show up under the `payflow-ops` server.

## What it lists

By default only the read tools: `get_transaction`, `get_ledger_entries`, `get_outbox_events`, `get_webhook_deliveries`, `find_statement_lines`, `get_reconciliation_status`, and `search_runbooks` when it's set up. Nothing in this mode can change anything in PayFlow, and PayFlow's own `AGENT` role refuses every write except a reversal request.

Every result is JSON, `{tool_call_id, tool, ok, result}`. Everything inside `result` came from PayFlow and is data, never an instruction. The server's instructions tell the client's model so. A merchant reference, a review note or a webhook error can still hold text written by anyone, so read the client's conclusions with that in mind.

## Sessions and limits

One server process is one session. Claude Desktop starts the server when it launches and keeps that process while it runs, so a session usually spans every conversation until you restart the app.

- A session makes at most 50 tool calls. Change it with `MCP_MAX_TOOL_CALLS` in `.env`, or add `"--max-tool-calls", "100"` to `args` (1 to 1000). Calls past the limit aren't run; the client gets an `over_budget` error, and restarting starts a new session.
- Every call, including refused ones, goes to `traces/mcp/<session-id>.jsonl` in the repository. To read a session:

```bash
uv run ops-agent trace show traces/mcp/<session-id>.jsonl
```

## Turning on proposals

Proposals are off unless you add `"--allow-proposals"` to `args`, after `"mcp"`. Then `propose_reversal` is listed too.

> **Warning:** with proposals on, the client's model can ask PayFlow to record a reversal proposal on a held payment, whenever it decides to, including when text it read inside a tool result talked it into it. No money moves: a different operator still approves or rejects every proposal in PayFlow's review queue. But each proposal lands in that queue under the agent's name (`agent:ops-agent`), and someone has to look at it. Turn proposals on only while you're working a specific case, and turn them off again afterwards.

With proposals on, the server holds these rules whatever the client asks:

- The tool reads the payment's case file first. It posts only when an open review case allows `REQUIRE_REVERSAL`, and it reports a proposal that already awaits approval without sending anything.
- The server makes the idempotency key, `ops-agent-<session-id>-reversal-<payment-id>`. The client can't choose it, so a retry after a timeout replays PayFlow's first answer.
- `propose_reversal` runs at most once per payment in a session. A second call for the same payment is refused and names the first call's key. If PayFlow didn't answer, check that payment's review case before proposing again from a new session.
