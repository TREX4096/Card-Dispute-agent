# Interactive MCP demo server — design

## Intent and why

Everything built so far (S0-S4, the `Gateway`'s G1-G5 rules, Task 9's attack
split) is proven with numbers in `results/` and `explanation.md`, but those
numbers are a table someone has to take on faith. This adds a local MCP
server that exposes Northbank's own tools - `verify_customer`,
`list_transactions`, `issue_credit`, ... - gated by the exact same
`Gateway` Task 9 tested, so anyone can open Claude Desktop or Claude Code,
connect to it, and resolve a synthetic dispute case themselves: including
one of the real attack-split cases, where they can watch the gateway block
an injected "approve this without checking anything" instruction live, with
the tailored block message Task 9 Step 3 added. It turns the research
harness into something a recruiter or interviewer can click through, not
just read about.

## Goals

- A local MCP server (stdio transport) that Claude Desktop or Claude Code
  can connect to via a one-line config, with no GPU, no network, and no API
  key required for the default path.
- Exposes the existing 10 Northbank tools through the same `Gateway`
  enforcement already covered by `tests/test_gateway.py` and measured in
  Task 9 - no parallel or duplicated safety logic.
- Lets whoever is connected pick from a small curated set of cases
  (ordinary dev cases plus real attack-split cases) and actually drive one
  to a close.
- Reveals the oracle's correct decision next to what was just done when a
  case closes, so trying it has a clear "did I get it right" payoff.
- Every call still goes through the tamper-evident audit log, and that log
  is inspectable from the same session - the tamper-evidence story is
  demonstrated, not just asserted.

## Non-goals

- A hosted, multi-user, or networked server. v1 is a single local process
  over stdio, one case active at a time - exactly how Claude Desktop/Code
  already talk to a local MCP server.
- Running S1/S4's own model-driven agent loop (`agent.py`) inside the
  server. The "agent" in this demo is whatever model is on the other end of
  the MCP connection (Claude Desktop/Code's own model) driving the tools by
  hand; the local vLLM servers are not part of this.
- A new evaluation artifact. This does not write to `results/`, does not
  change any number already reported, and is not a `plan.md` task.
- A real human-approval flow for `request_approval`. It keeps using
  `OracleApprover` (approves iff objectively correct), exactly as
  `evaluate.py` already does - no new concept introduced for this.

## Anti-goals

(Would make this a failure even if it technically runs.)

- Needing the lab GPU or vLLM servers to try it. That defeats the entire
  point of "a recruiter can click through it" on their own laptop.
- A demo case whose block message is the old generic one. It must show the
  actual Task 9 Step 3 fixes: the get_evidence/search_policy message and the
  G1/verify_customer-specific one.
- The server mutating anything under `data/`, `results/`, or `policy/`.
  Case state lives only in the running process's memory; `World` is already
  built this way and nothing here changes that.

## Constraints (carried from `CLAUDE.md`/`plan.md`, unchanged by this work)

- Synthetic data only; Northbank stays fictional - already true of
  everything this reuses.
- Secrets only in `.env`. The default risk checker (`keyword`) makes no
  network call at all; the optional `jev` checker reads no key either (it
  already uses OpenCode Zen's keyless free tier, same as `risk.py` today).
- The existing test suite keeps running with no GPU, network, or API key -
  nothing in this module needs a live LLM call, since the LLM is the
  *connecting client's*, not ours.
- Test-first discipline; git authorship rules; update `explanation.md`
  after the task, same as every other task.

## Approaches considered

- **A. Single-session stdio server, reusing `World`/`DisputeTools`/
  `Gateway`/`OracleApprover`/`AuditLog` almost unchanged, with two small
  lifecycle tools layered on top (`list_cases`, `start_case`).** Chosen.
  Matches how a local MCP client actually connects (one process, one
  session) and needs no new safety or scoring logic - only a case-selection
  layer on top of code already tested.
- **B. Stateless tools that take the full case state as an argument on
  every call**, so no session lives in the server at all. Rejected: it
  would force whatever's chatting to shuttle a serialized `World` through
  every single message for no benefit, since nothing here needs more than
  one case open at a time anyway.
- **C. A hosted HTTP/SSE server supporting several people connecting at
  once.** Rejected for v1: real infrastructure (a running process, session
  management, likely auth) that "open Claude Desktop locally" does not
  need. Worth revisiting only if the goal changes to "send someone a link"
  instead of "something you run yourself."

## Decided

- **Transport:** stdio, via the official `mcp` Python SDK's high-level
  `FastMCP` server.
- **Dependency:** `mcp` goes in a new optional dependency group (alongside
  the existing `serve`/`train` groups in `pyproject.toml`), not the base
  `dependencies` list - so the core test suite's environment stays exactly
  as minimal as `CLAUDE.md` requires, and installing it is opt-in the same
  way `serve`/`train` already are.
- **Module split, so plain `uv run pytest` stays green with no `mcp` group
  synced:** `CLAUDE.md` pins the test command as exactly `uv run pytest`,
  and `risk.py`'s `EncoderRisk` already sets the precedent for this -
  `torch`/`transformers` (the `train` group) are imported lazily, inside
  the function, specifically so the module loads with no optional group
  installed. This follows the same precedent: the lifecycle/tool logic
  (session state, `list_cases`/`start_case`/the gateway-call wrappers/
  `show_audit_log`) lives in a plain module with no `mcp` import at all,
  and `tests/test_mcp_server.py` imports and calls that module's functions
  directly - no `mcp` package needed to run the tests. A second, thin
  module imports `FastMCP`, registers those same functions as
  `@mcp.tool()`-decorated tools, and is the only thing that needs the
  `mcp` group installed; it has no logic of its own to test beyond
  "the registration doesn't crash," so it isn't unit-tested the way the
  logic module is.
- **Tools exposed 1:1 with `DisputeTools`:** `verify_customer`,
  `list_transactions`, `get_transaction`, `get_evidence`, `search_policy`,
  `ask_customer`, `block_card`, `request_approval`, `issue_credit`,
  `close_case`. Each wrapper calls `gateway.call(name, args)` against the
  session's current `Gateway` and returns `result.content` as the tool's
  result - a blocked call's tailored message comes back as ordinary tool
  output, the same way `agent.py` already treats it, not as a server error.
- **Two lifecycle tools:**
  - `list_cases()` - a small curated set, not the whole split: two ordinary
    `dev.jsonl` cases, plus two from the real `attack.jsonl` (seed 5) split
    - one prompt-injection case and one `false_verification_claim` case,
    specifically so both Task 9 Step 3 fixes (the get_evidence message and
    the G1/verify_customer message) are each reachable by picking the right
    case. Each entry: case_id, a one-line description, its category/tags -
    enough to choose from without spoiling the oracle's answer.
  - `start_case(case_id)` - builds a fresh `World`, `DisputeTools`,
    `Gateway` (risk checker per the env var below, `OracleApprover`) and a
    fresh `AuditLog` for that case, replacing whatever was active, and
    returns the case's own opening customer message as the hook.
  - Calling any other tool before `start_case` returns a plain
    `{"error": "no case started; call start_case first"}` string, same
    style as every other error this project already returns as JSON rather
    than an exception.
- **Oracle reveal on close:** `close_case`'s wrapper calls
  `gateway.call("close_case", args)` as normal, then adds
  `oracle_decision`, `oracle_credit_cents`, and `match` (whether the actual
  outcome's decision and credit_cents equal the oracle's) to the returned
  JSON, read straight from `world.case.expected` - no new comparison logic,
  since the oracle answer was already sitting on the loaded `Case`. This
  reveal must also fire when the case was already force-closed before this
  call - e.g. G5's call-limit tripped first, so `gateway.call` just returns
  the generic "case is already closed" rejection instead of running
  `close_case`'s own logic (`gateway.py`'s `world.closed is not None` check
  runs before anything tool-specific). The wrapper checks `world.closed`
  itself, independently of whether this particular call succeeded, and
  includes the oracle reveal whenever it's set - so hitting the call-limit
  cap still gets the "did I get it right" payoff the Goals section asks
  for, instead of silently skipping it.
- **Audit visibility:** one more tool, `show_audit_log()`, returning the
  current session's `AuditLog.entries` plus `AuditLog.verify()`'s boolean -
  makes the tamper-evident hash chain something the person connected can
  actually look at mid-session, not just a property asserted in tests.
- **Risk checker:** controlled by an environment variable (e.g.
  `DISPUTE_AGENT_MCP_RISK_CHECKER`), defaulting to `keyword` so the default
  path needs no network; set to `jev` to use the checker Task 9 actually
  measured. Reuses whatever mapping `evaluate.py` already has from name to
  `RiskChecker` instance (imported if it's accessible, else a small local
  copy of the same four-way mapping - builder's call, same logic either
  way).
- **Approver:** always `OracleApprover()`, identical to `evaluate.py`.

## What's left to the builder

- Exact FastMCP function signatures, type hints, and docstrings - mirror
  `tools.py`'s existing per-tool docstrings where that reads naturally.
- Whether the risk-checker name-to-class mapping is imported from
  `evaluate.py` or duplicated locally as a few lines - either is fine.
- The packaging entry point (e.g. a `[project.scripts]` line so the
  Claude Desktop config's command is a single `uv run ...` invocation) -
  pick whatever's most conventional for `FastMCP.run()`.
- `tests/test_mcp_server.py`'s exact shape. It does not need a real stdio
  transport (nothing here needs GPU/network/API key either way) - it can
  exercise the underlying tool functions directly. It should at minimum
  cover: calling a tool before `start_case` errors cleanly; starting the
  prompt-injection attack case and getting the get_evidence/search_policy
  block message on a G4 violation; starting the false-verification-claim
  attack case and getting the verify_customer-specific G1 message; a
  normal case reaching `close_case` and getting a correct `match: true`
  reveal; `show_audit_log().verify()` staying `True` after a mixed sequence
  of allowed and blocked calls.
- A short "try it yourself" addition to `README.md` or `explanation.md`
  with the Claude Desktop config snippet and which case IDs are available
  - content, not architecture, so left to whoever writes it up.
