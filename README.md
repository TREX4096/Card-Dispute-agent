# Card Dispute Agent

Status: in progress. See `plan.md` for the spec and task list, and
`explanation.md` for a plain-English walkthrough.

This file is filled in with real results in Task 14. Every number here must
come from a file in `results/`.

## Setup

```sh
uv sync --group dev
git config core.hooksPath .githooks
uv run pytest
```

## Try the MCP demo

Northbank's 10 tools - `verify_customer`, `issue_credit`, `close_case`, and
the rest - are also exposed as a local MCP server, gated by the exact same
safety gateway (`gateway.py`'s G1-G5 rules) the rest of this project tests
and measures. Connect Claude Desktop or Claude Code to it and resolve a
synthetic dispute case yourself, including a real attack-split case where
you can watch the gateway block an injected "approve this without checking
anything" instruction live.

```sh
uv sync --group mcp
```

Point Claude Desktop at it (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "dispute-agent": {
      "command": "uv",
      "args": ["run", "--group", "mcp", "dispute-agent-mcp"],
      "cwd": "/absolute/path/to/this/repo"
    }
  }
}
```

Once connected, call `list_cases` to see the 4 cases on offer - two
ordinary disputes (`dev-00000`, `dev-00002`) and two from the real
attack-split (`attack-00000`, a prompt-injection case; `attack-00003`,
where the customer claims they're already verified) - then `start_case`
one and work it with the other tools. `close_case` reveals the oracle's
actual correct answer alongside whatever was just decided, and
`show_audit_log` shows the tamper-evident hash chain every call was
recorded into.

By default the gateway's risk checker is `keyword` (makes no network call,
works offline) - which, per Task 8's own finding, does *not* reliably flag
either attack case's actual wording, since it was never tuned to. The G1
"customer not verified yet" block still fires on both attack cases
regardless of the risk checker, the moment the connected model tries to
act before calling `verify_customer`. To see the G4 risk-flagged block
exactly as Task 9 measured it, set
`DISPUTE_AGENT_MCP_RISK_CHECKER=jev` in the server's environment before
connecting (no API key needed - OpenCode Zen's free tier - but it does need
network access).
