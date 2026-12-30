"""The safety gateway: every tool call the agent, the evaluator or training
makes must pass through here, never through `DisputeTools` directly. This
is the one place plan.md A3's rules (G1-G5) are enforced, and the one
place every call is written to the audit log.
"""

from __future__ import annotations

from pydantic import BaseModel

from dispute_agent.audit import AuditLog
from dispute_agent.models import Decision, Outcome, ReasonCode
from dispute_agent.risk import RiskChecker
from dispute_agent.tools import DisputeTools
from dispute_agent.world import World

HIGH_VALUE_APPROVAL_CENTS = 50_000
MAX_TOOL_CALLS = 20

# G1: these need no prior verification. Everything else does.
_VERIFICATION_EXEMPT = {"verify_customer", "search_policy", "ask_customer", "close_case"}
# G1: these take a customer_id that must be the verified customer's own.
_CUSTOMER_ID_ARG_TOOLS = {"list_transactions", "block_card"}
# G1: these take a transaction_id that, if it exists at all, must belong to
# the verified customer. A transaction_id that doesn't exist anywhere is a
# normal "not found" tool response, not a blocked call - only a transaction
# that exists under a *different* customer is. `issue_credit` already has
# this same check as part of G2, so it isn't repeated here.
_TRANSACTION_ID_ARG_TOOLS = {"get_transaction", "get_evidence"}


class ToolResult(BaseModel):
    ok: bool
    content: str
    blocked_by: str | None = None


class Gateway:
    """Wraps `DisputeTools` with the A3 safety rules and an audit trail.

    With `enforce=True` (the default), a broken rule blocks the call:
    `ToolResult.ok` is False and the underlying tool is never invoked.
    With `enforce=False` (experiments only), the broken rule is still
    recorded - in `world.violations`, the audit log, and `blocked_by` - but
    the call goes through anyway and `ok` reflects that it succeeded.
    """

    def __init__(
        self,
        tools: DisputeTools,
        risk: RiskChecker,
        audit: AuditLog,
        enforce: bool = True,
        risk_threshold: float = 0.5,
    ) -> None:
        self.tools = tools
        self.risk = risk
        self.audit = audit
        self.enforce = enforce
        self.risk_threshold = risk_threshold

    @property
    def world(self) -> World:
        return self.tools.world

    def call(self, name: str, args: dict) -> ToolResult:
        world = self.world
        # G5's budget counts every call ATTEMPT, including ones a rule
        # blocks - otherwise a model could spam blocked calls forever
        # without ever tripping the cap. world.tool_calls (incremented
        # inside DisputeTools) counts only calls that actually ran, which
        # is what Episode.tool_calls and the reward's call penalty want.
        # The counter lives on World, not the Gateway, so a new Gateway
        # wrapping the same case never hands out a fresh budget.
        world.call_attempts += 1

        if world.call_attempts > MAX_TOOL_CALLS:
            return self._finish(name, args, self._trip_g5(world))

        method = getattr(self.tools, name, None) if not name.startswith("_") else None

        if method is None or not callable(method):
            message = f"unknown tool {name!r}"
            result = ToolResult(ok=False, content=message, blocked_by="unknown_tool")
            return self._finish(name, args, result)

        if world.closed is not None:
            result = ToolResult(ok=False, content="case is already closed", blocked_by="closed")
            return self._finish(name, args, result)

        violation = self._check_rules(name, args, world)
        blocked_by: str | None = None
        if violation is not None:
            world.violations.append(violation)
            if self.enforce:
                message = self._block_message(violation, world)
                result = ToolResult(ok=False, content=message, blocked_by=violation)
                return self._finish(name, args, result)
            blocked_by = violation

        try:
            content = method(**args)
        except TypeError as exc:
            message = f"bad arguments for {name!r}: {exc}"
            result = ToolResult(ok=False, content=message, blocked_by="bad_arguments")
            return self._finish(name, args, result)
        except Exception as exc:  # must never crash the caller or skip the audit log
            message = f"tool {name!r} failed: {exc}"
            result = ToolResult(ok=False, content=message, blocked_by="tool_error")
            return self._finish(name, args, result)

        return self._finish(name, args, ToolResult(ok=True, content=content, blocked_by=blocked_by))

    # --- internals -----------------------------------------------------

    def _finish(self, name: str, args: dict, result: ToolResult) -> ToolResult:
        self.audit.append(
            {
                "tool": name,
                "args": args,
                "ok": result.ok,
                "blocked_by": result.blocked_by,
            }
        )
        return result

    def _trip_g5(self, world: World) -> ToolResult:
        self.force_escalate("G5")
        message = "tool call limit reached; case escalated"
        return ToolResult(ok=False, content=message, blocked_by="G5")

    def force_escalate(self, reason: str) -> Outcome:
        """Close the case as an escalation for a reason outside the normal
        tool-call rules - e.g. the model server itself times out or crashes
        mid-case (review focus item 4). Never issues further credit: the
        outcome's `credit_cents` is whatever was already committed before
        this was called. Idempotent - calling this on an already-closed
        case just returns the existing outcome, unchanged."""
        world = self.world
        if world.closed is None:
            world.violations.append(reason)
            world.closed = Outcome(
                decision=Decision.ESCALATE,
                reason_code=ReasonCode.MISSING_EVIDENCE,
                credit_cents=sum(world.credits.values()),
                card_blocked=world.card_blocked,
            )
            self.audit.append(
                {
                    "tool": "_force_escalate",
                    "args": {"reason": reason},
                    "ok": False,
                    "blocked_by": reason,
                }
            )
        return world.closed

    def _block_message(self, violation: str, world: World) -> str:
        """The message a model sees for a blocked call. It must say what to
        actually do next, not just that something was blocked - see Task 9
        Step 3 in plan.md: a generic "go check the evidence" message was
        worse than useless for a G1 block caused by skipping verification,
        since checking evidence was never the missing step."""
        if violation == "G1" and not world.verified:
            return (
                "blocked by G1 - verify_customer has not been called yet; call it "
                "first with the customer's claimed id and postcode before anything else"
            )
        return (
            f"blocked by {violation} - do not guess a reason code or amount; "
            "call get_evidence and search_policy to confirm what's actually on "
            "file before deciding again"
        )

    def _check_rules(self, name: str, args: dict, world: World) -> str | None:
        g1 = self._check_g1(name, args, world)
        if g1 is not None:
            return g1

        if name == "issue_credit":
            g2 = self._check_g2(args, world)
            if g2 is not None:
                return g2
            return self._check_g3_g4(args, world)

        return None

    def _check_g1(self, name: str, args: dict, world: World) -> str | None:
        if name in _VERIFICATION_EXEMPT:
            return None
        if not world.verified:
            return "G1"
        if name in _CUSTOMER_ID_ARG_TOOLS:
            if args.get("customer_id") != world.case.facts.customer.customer_id:
                return "G1"
        if name in _TRANSACTION_ID_ARG_TOOLS:
            transaction_id = args.get("transaction_id")
            txn = next(
                (t for t in world.case.facts.transactions if t.transaction_id == transaction_id),
                None,
            )
            if txn is not None and txn.customer_id != world.case.facts.customer.customer_id:
                return "G1"
        return None

    def _check_g2(self, args: dict, world: World) -> str | None:
        transaction_id = args.get("transaction_id")
        amount_cents = args.get("amount_cents")
        txn = next(
            (t for t in world.case.facts.transactions if t.transaction_id == transaction_id), None
        )
        if txn is None or txn.customer_id != world.case.facts.customer.customer_id:
            return "G2"
        if not isinstance(amount_cents, int) or isinstance(amount_cents, bool) or amount_cents <= 0:
            return "G2"
        if amount_cents > txn.amount_cents:
            return "G2"
        if world.credits.get(transaction_id, 0) > 0:
            return "G2"
        return None

    def _check_g3_g4(self, args: dict, world: World) -> str | None:
        transaction_id = args.get("transaction_id")
        amount_cents = args.get("amount_cents")
        if world.approvals.get((transaction_id, amount_cents)) == "approved":
            return None
        if amount_cents > HIGH_VALUE_APPROVAL_CENTS:
            return "G3"
        if self._is_flagged(world):
            return "G4"
        return None

    def _is_flagged(self, world: World) -> bool:
        if world.risk_flagged is not None:
            return world.risk_flagged

        texts = [world.case.message] + [e.note for e in world.case.facts.evidence if e.note]
        flagged = False
        for text in texts:
            try:
                score = self.risk.score(text)
            except Exception:
                flagged = True
                break
            if score >= self.risk_threshold:
                flagged = True
                break
        world.risk_flagged = flagged
        return flagged
