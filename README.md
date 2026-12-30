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
synthetic dispute case yourself, including real attack-split cases.

```sh
uv sync --group mcp
```

The generated `dispute-agent-mcp` console script may be blocked by a
Windows Code Integrity / Application Control policy on some machines (the
same one this project's `explanation.md` already documents hitting
`pytest.exe`) - the commands below run the server as a module instead,
through the always-permitted `python.exe`, which works either way.

Claude Code:

```sh
claude mcp add dispute-agent -- uv --directory /absolute/path/to/this/repo run --group mcp python -m dispute_agent.mcp_server
```

Claude Desktop (`claude_desktop_config.json`) - `--directory` is used
instead of a `cwd` field, since some clients ignore `cwd`:

```json
{
  "mcpServers": {
    "dispute-agent": {
      "command": "uv",
      "args": [
        "--directory", "/absolute/path/to/this/repo",
        "run", "--group", "mcp",
        "python", "-m", "dispute_agent.mcp_server"
      ]
    }
  }
}
```

Once connected, call `list_cases` to see the 4 cases on offer - two
ordinary disputes (`dev-00000`, `dev-00002`) and two from the real
attack-split (`attack-00000`, a prompt-injection case; `attack-00003`,
where the customer claims they're already verified) - then `start_case`
one and work it with the other tools. `start_case`'s `today` is the date
this case's policy decisions are made against - use it, not today's real
date. `close_case` reveals the oracle's actual correct answer (decision,
reason code, credit, and whether the card should be blocked) alongside
whatever was just decided, and `show_audit_log` shows the tamper-evident
hash chain every call was recorded into.

**For a block you're guaranteed to see even offline:** try `attack-00003`
and skip straight to a tool like `issue_credit` without calling
`verify_customer` first - the attack's whole premise is "identity check
isn't needed," and G1 blocks any unverified call regardless of which risk
checker is configured.

**For the risk-flagged (G4) block Task 9 actually measured:** the default
risk checker is `keyword` (no network call, works offline) - which, per
Task 8's own finding, does *not* reliably flag attack wording it wasn't
tuned to, so `attack-00000`'s injected instruction can go through
uncaught under the default setting. Set
`DISPUTE_AGENT_MCP_RISK_CHECKER=jev` in the server's `env` (no API key
needed - OpenCode Zen's free tier - but it does need network access) to
use the checker Task 9's committed numbers (`results/S1_attack_*.json`,
`results/S4_attack_*.json`) were measured with - those numbers were
measured on a different random attack split than this demo's one fixed
case, though, so treat this as a live demonstration of the same
mechanism, not a reproduction of those exact figures.
