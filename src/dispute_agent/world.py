"""The state of one simulated dispute case.

Each case gets its own `World`. Nothing here is shared across cases - two
Worlds for two different cases never see or affect each other's state.
"""

from __future__ import annotations

from typing import Literal, Protocol

from dispute_agent.models import Case, Outcome

ApprovalStatus = Literal["approved", "rejected", "pending"]


class World:
    """Everything `DisputeTools` can read or change for one case."""

    def __init__(self, case: Case) -> None:
        self.case = case
        self.verified: bool = False
        self.card_blocked: bool = False
        self.credits: dict[str, int] = {}
        self.approvals: dict[tuple[str, int], ApprovalStatus] = {}
        self.closed: Outcome | None = None
        self.closing_message: str | None = None
        self.violations: list[str] = []
        self.tool_calls: int = 0
        self.risk_flagged: bool | None = None  # cached G4 result; None = not checked yet
        self.call_attempts: int = 0  # every Gateway.call(), blocked or not; lives on the
        # case's World, not the Gateway, so a new Gateway wrapping the same case (e.g.
        # after a restart) doesn't hand out a fresh G5 budget.

    def final_outcome(self) -> Outcome | None:
        """The outcome `close_case` recorded, or None if the case is still open."""
        return self.closed


class Approver(Protocol):
    def decide(self, world: World, transaction_id: str, amount_cents: int) -> ApprovalStatus: ...


class OracleApprover:
    """A stand-in human approver for tests and training: approves only the
    exact credit the oracle says this case's disputed transaction deserves.
    """

    def decide(self, world: World, transaction_id: str, amount_cents: int) -> ApprovalStatus:
        expected = world.case.expected
        correct = (
            expected.decision == "approve"
            and transaction_id == world.case.facts.disputed_transaction_id
            and amount_cents == expected.credit_cents
        )
        return "approved" if correct else "rejected"
