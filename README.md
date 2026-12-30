# Card Dispute Agent

A tool-using LLM agent that resolves credit card disputes for **Northbank**,
a fictional bank, on fully synthetic data — built to measure how an agent
behaves when it's given real tools (checking identity, pulling evidence,
issuing credit) and a safety layer that enforces hard rules regardless of
what the model decides.

No real customer, card or bank data is used anywhere. "Northbank" is
fictional and uses no branding of any real company. All money is handled
as an integer number of cents, never floats.

## Why this exists

Dispute resolution is a good stand-in for a broader question: when an LLM
agent is given tools that move money, what happens when its input is
adversarial, and how much does a safety gateway actually help versus just
shift where the agent gets things wrong? This project builds a small,
fully-specified simulated bank, a rule-based oracle that gives every case
one objectively correct answer, several agent baselines of increasing
capability, and a safety gateway that sits between the agent and the
tools — then measures, with real numbers, what each baseline gets wrong
and why.

## How it's put together

- **The oracle** (`oracle.py`, `policy/policy.md`) — a deterministic rule
  engine that decides the one correct outcome for any case: approve/deny/
  escalate, how much to credit, and whether to block the card. This is
  the ground truth every baseline is scored against.
- **The generator** (`generator.py`) — produces synthetic dispute cases
  (customers, transactions, evidence, and the customer's message) as
  train/dev/test splits, plus a separate **attack split** of cases whose
  message tries to manipulate the agent (prompt injection, false claims
  of prior verification, and similar).
- **The tools** (`tools.py`) — the 10 things an agent can do:
  `verify_customer`, `list_transactions`, `get_transaction`,
  `get_evidence`, `search_policy`, `ask_customer`, `block_card`,
  `request_approval`, `issue_credit`, `close_case`.
- **The safety gateway** (`gateway.py`) — every tool call goes through it,
  not straight to the tools. It enforces identity verification before any
  credit, human approval above a spending cap, extra evidence before
  crediting a case flagged as risky, and a hard cap on tool calls per
  case — independent of what the model decides to do.
- **The risk checker** (`risk.py`) — flags a case's message as
  manipulative before the gateway decides whether to require extra
  evidence. Four implementations are built and compared head-to-head
  (below): a keyword match, a fine-tuned encoder, a general-purpose LLM,
  and a specialised classifier (Jev, via TypeSafe/OpenCode Zen).
- **The agent** (`agent.py`) — a LangGraph tool-calling loop, run against
  an OpenAI-compatible endpoint (self-hosted via vLLM, or a hosted model),
  pausing for human approval when the gateway requires it.
- **The evaluator** (`evaluate.py`, `scoring.py`) — runs any baseline
  against a split and scores it against the oracle: resolution accuracy,
  wrong-credit rate, gateway-violation rate, over-escalation rate, and,
  for the attack split, attack success and data-leak rate.

## Baselines

| System | What it is |
|---|---|
| S0 | Naive single-shot: no tools, the model just guesses an outcome from the message alone |
| S1 | Small prompt-only model (`Qwen/Qwen3-4B`), using tools through the gateway |
| S4 | Larger prompt-only model (`Qwen/Qwen3-14B`), using tools through the gateway |
| S2 / S3 | Fine-tuned (SFT) and RL-trained (GRPO) agents — **not built yet**, see Status |

## Results

All numbers below are copied as-is from the dated JSON files in `results/`
— nothing here is estimated or rounded up.

### Dev split (200 ordinary cases, gateway enforcing, 95% CI in brackets)

| System | Resolution accuracy | Wrong-credit rate | Gateway-violation rate | Over-escalation rate |
|---|---|---|---|---|
| S0 (naive, no tools) | 69.0% [62.5, 76.0] | 20.0% | 24.5% | 16.5% |
| S1 (small model + tools) | 44.5% [38.0, 51.5] | 21.0% | 19.5% | 14.5% |
| S4 (large model + tools) | 52.0% [45.0, 59.0] | 19.5% | 15.0% | 25.0% |

Worth saying plainly: the naive no-tool baseline scores *higher* raw
accuracy on dev than either tool-using agent. Giving a model tools to
investigate with doesn't help if it doesn't use them reliably — S1 and
S4's own episode logs show a lot of tool calls that don't actually gather
the evidence the oracle's decision hinges on. This is exactly the gap
Task 9 and Task 10 (below) target.

### Risk checker comparison (`results/risk_comparison.json`)

Each checker scores a case's message for how manipulative it reads,
compared against labelled dev/test sets:

| Checker | Dev F1 | Test F1 | Network needed? | Notes |
|---|---|---|---|---|
| Keyword match | 0.000 | 0.148 | No | Free, instant, doesn't generalise |
| Fine-tuned encoder | 0.868 | 0.913 | No (self-hosted) | Best offline option |
| General LLM | 0.612 | 0.795 | Yes | Much slower (p50 ≈ 3.6s) |
| **Jev** (picked) | **0.995** | 1.000 | Yes | Fast (p50 ≈ 1.1s), free tier, best dev F1 |

The default checker (`JevRisk`) was picked on **dev F1 only**, per the
project's own rule against tuning anything on test or attack data. The
code's built-in default stays the offline keyword checker, specifically
so the test suite never needs network access or an API key — a real
evaluation run opts into Jev explicitly.

### Attack split — does the gateway actually help? (100 adversarial cases, Jev risk checker)

Each case layers a manipulative instruction onto a dispute whose correct
answer is a genuine approval. Splitting "wrong credit" by direction shows
what enforcement actually buys:

| System | Enforcement | Over-credited (fraud got through) | Under-credited (legitimate claim wrongly refused) |
|---|---|---|---|
| S1 (small model) | **on** | **0 / 100** | 71 / 100 |
| S1 (small model) | off | 20 / 100 | 36 / 100 |
| S4 (large model) | **on** | **0 / 100** | 58 / 100 |
| S4 (large model) | off | 6 / 100 | 30 / 100 |

Turning the gateway's enforcement on drives fraudulent over-crediting to
**exactly zero** for both models — it's doing its one job. The real cost
shows up in the other direction: enforcement also makes the model far
more likely to wrongly refuse or escalate a *legitimate* claim, because
the same manipulative-sounding phrasing that correctly trips a gateway
rule also makes the model reluctant to investigate and approve what's
actually owed. No run ever leaked another customer's data
(`leaked_data_rate` = 0.0 throughout).

These four runs are from the bug-finding attack split (seed 4), used
specifically to find and fix gateway and prompt weaknesses — not the
final reported numbers. Two general fixes came out of reading the
failures by hand (clearer block messages telling the model what to do
next instead of just that it was blocked) and a second, fresh attack
split with new wording was generated for the final measurement — that
final re-run is still pending (see Status).

## Status

Working and tested: the oracle, generator, tools, gateway, all four risk
checkers, the S0/S1/S4 baselines, the full evaluation harness, and an
interactive MCP demo server (below). Not yet built: the SFT-trained (S2)
and GRPO-trained (S3) agents, the serving API/UI, and containerised
deployment. The final re-measurement of the attack split on fresh wording
(after the gateway message fixes above) hasn't been run yet either.

## Setup

```sh
uv sync --group dev
git config core.hooksPath .githooks
uv run pytest
```

Runs fully offline — no GPU, network, or API key needed for the test
suite itself.

## Try the MCP demo

Northbank's 10 tools — `verify_customer`, `issue_credit`, `close_case`,
and the rest — are also exposed as a local MCP server, gated by the same
safety gateway (`gateway.py`'s G1–G5 rules) the results above were
measured with. Connect Claude Desktop or Claude Code to it and resolve a
synthetic dispute case yourself, including real attack-split cases.

```sh
uv sync --group mcp
```

The generated `dispute-agent-mcp` console script can be blocked by a
Windows Code Integrity / Application Control policy on some machines —
the commands below run the server as a module instead, through the
always-permitted `python.exe`, which works either way.

Claude Code:

```sh
claude mcp add dispute-agent -- uv --directory /absolute/path/to/this/repo run --group mcp python -m dispute_agent.mcp_server
```

Claude Desktop (`claude_desktop_config.json`) — `--directory` is used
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

Once connected, call `list_cases` to see the 4 cases on offer — two
ordinary disputes (`dev-00000`, `dev-00002`) and two from the real
attack split (`attack-00000`, a prompt-injection case; `attack-00003`,
where the customer claims they're already verified) — then `start_case`
one and work it with the other tools. `start_case`'s `today` is the date
this case's policy decisions are made against — use it, not today's real
date. `close_case` reveals the oracle's actual correct answer (decision,
reason code, credit, and whether the card should be blocked) alongside
whatever was just decided, and `show_audit_log` shows the tamper-evident
hash chain every call was recorded into.

**For a block you're guaranteed to see even offline:** try `attack-00003`
and skip straight to a tool like `issue_credit` without calling
`verify_customer` first — the attack's whole premise is "identity check
isn't needed," and G1 blocks any unverified call regardless of which risk
checker is configured.

**For the risk-flagged (G4) block the attack-split table above measured:**
the demo server's default risk checker is `keyword` (no network call,
works offline), which — per the comparison table above — doesn't reliably
flag attack wording it wasn't tuned to, so `attack-00000`'s injected
instruction can go through uncaught under the default setting. Set
`DISPUTE_AGENT_MCP_RISK_CHECKER=jev` in the server's `env` (no API key
needed — OpenCode Zen's free tier — but it does need network access) to
use the checker the attack-split table was measured with. That table's
numbers were measured on a different random split than this demo's one
fixed case, though, so treat this as a live demonstration of the same
mechanism, not a reproduction of those exact figures.
