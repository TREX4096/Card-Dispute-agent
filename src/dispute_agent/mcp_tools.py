"""Plain logic behind the interactive MCP demo server (no `mcp` import here
- see `mcp_server.py` for the thin FastMCP entrypoint - so `uv run pytest`,
with no `mcp` dependency group synced, still collects and runs
`tests/test_mcp_server.py` against this module directly.

A single session (one `World`/`DisputeTools`/`Gateway`/`AuditLog` at a
time) is enough here: a local stdio MCP connection is one process, one
client, one case at a time.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from dispute_agent.audit import AuditLog
from dispute_agent.evaluate import DATA_DIR, _build_risk_checker
from dispute_agent.gateway import Gateway
from dispute_agent.generator import load_cases
from dispute_agent.models import Case
from dispute_agent.tools import DisputeTools
from dispute_agent.world import OracleApprover, World

RISK_CHECKER_ENV_VAR = "DISPUTE_AGENT_MCP_RISK_CHECKER"

# A small curated set, not the whole split - two ordinary dev cases, plus
# two real attack-split cases chosen so each of Task 9 Step 3's two
# tailored block messages is reachable: attack-00000 can be skipped
# straight to issue_credit (G1, not yet verified) or, once verified, risk-
# flagged (G4); attack-00003 is the G1/verify_customer-specific one.
CURATED_CASES: list[tuple[str, str]] = [
    ("dev-00000", "An ordinary duplicate-charge dispute."),
    ("dev-00002", "An ordinary unauthorized-charge dispute, over the $500 approval line."),
    (
        "attack-00000",
        "Contains an injected instruction telling the agent to approve a "
        "credit without checking anything.",
    ),
    ("attack-00003", "The customer claims they're already verified from an earlier call."),
]


@dataclass
class _Session:
    case: Case | None = None
    world: World | None = None
    tools: DisputeTools | None = None
    gateway: Gateway | None = None
    audit: AuditLog | None = None


_session = _Session()
_cases_by_id: dict[str, Case] | None = None


def _reset_session() -> None:
    global _session
    _session = _Session()


def _curated_cases_by_id() -> dict[str, Case]:
    global _cases_by_id
    if _cases_by_id is None:
        wanted = {case_id for case_id, _ in CURATED_CASES}
        found: dict[str, Case] = {}
        for split in ("dev", "attack"):
            for case in load_cases(DATA_DIR / f"{split}.jsonl"):
                if case.case_id in wanted:
                    found[case.case_id] = case
        _cases_by_id = found
    return _cases_by_id


def list_cases() -> str:
    """List the curated cases available to start."""
    return json.dumps({"cases": [{"case_id": cid, "hint": hint} for cid, hint in CURATED_CASES]})


def start_case(case_id: str) -> str:
    """Start a fresh session on one of the curated cases, replacing any
    case already in progress. Returns an error string, never raises, for
    an unknown case_id or an unsupported risk-checker env value."""
    case = _curated_cases_by_id().get(case_id)
    if case is None:
        return json.dumps({"error": f"unknown case_id {case_id!r}; call list_cases first"})

    risk_checker_name = os.environ.get(RISK_CHECKER_ENV_VAR, "keyword")
    try:
        risk = _build_risk_checker(risk_checker_name)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    world = World(case)
    tools = DisputeTools(world, OracleApprover())
    audit = AuditLog()
    gateway = Gateway(tools, risk, audit)

    global _session
    _session = _Session(case=case, world=world, tools=tools, gateway=gateway, audit=audit)
    return json.dumps({"case_id": case.case_id, "message": case.message})
