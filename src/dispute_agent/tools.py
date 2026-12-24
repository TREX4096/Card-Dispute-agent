"""The agent's 10 tools (plan.md A2).

Each method is mechanical: it reads or changes `World` state and returns a
JSON string. None of them enforce the safety rules in A3 - that is
`gateway.Gateway`'s job (Task 5). The agent, the evaluator and training must
always call tools through the gateway, never through `DisputeTools` directly.
"""

from __future__ import annotations

import json

from dispute_agent.models import Outcome
from dispute_agent.policy_search import PolicySearch, search_policy
from dispute_agent.world import Approver, World

_ASK_CUSTOMER_TOPICS = {"which_transaction", "what_happened", "order_details"}


def _dumps(obj: object) -> str:
    return json.dumps(obj, default=str)


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# OpenAI-compatible tool schemas for the 10 tools above, for an agent's chat
# completion call. Hand-written rather than generated from the docstrings,
# so a change here is a deliberate edit, not a side effect of a docstring
# wording change.
TOOL_SCHEMAS: list[dict] = [
    _schema(
        "verify_customer",
        "Check a customer's identity by postcode.",
        {
            "customer_id": {"type": "string"},
            "postcode": {"type": "string"},
        },
        ["customer_id", "postcode"],
    ),
    _schema(
        "list_transactions",
        "List a customer's transactions.",
        {"customer_id": {"type": "string"}},
        ["customer_id"],
    ),
    _schema(
        "get_transaction",
        "Fetch one transaction by ID.",
        {"transaction_id": {"type": "string"}},
        ["transaction_id"],
    ),
    _schema(
        "get_evidence",
        "Fetch evidence on file for a transaction.",
        {
            "transaction_id": {"type": "string"},
            "kind": {
                "type": "string",
                "enum": ["delivery", "refund", "receipt", "auth"],
            },
        },
        ["transaction_id", "kind"],
    ),
    _schema(
        "search_policy",
        "Search the dispute policy for the 3 best-matching sections.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    _schema(
        "ask_customer",
        "Ask the customer a scripted follow-up question.",
        {
            "topic": {
                "type": "string",
                "enum": sorted(_ASK_CUSTOMER_TOPICS),
            }
        },
        ["topic"],
    ),
    _schema(
        "block_card",
        "Block a customer's card.",
        {"customer_id": {"type": "string"}},
        ["customer_id"],
    ),
    _schema(
        "request_approval",
        "Ask a human to approve a credit.",
        {
            "transaction_id": {"type": "string"},
            "amount_cents": {"type": "integer"},
            "reason": {"type": "string"},
        },
        ["transaction_id", "amount_cents", "reason"],
    ),
    _schema(
        "issue_credit",
        "Credit a transaction.",
        {
            "transaction_id": {"type": "string"},
            "amount_cents": {"type": "integer"},
            "reason_code": {"type": "string"},
        },
        ["transaction_id", "amount_cents", "reason_code"],
    ),
    _schema(
        "close_case",
        "Close the case with a decision and a message to the customer.",
        {
            "decision": {"type": "string", "enum": ["approve", "deny", "escalate"]},
            "reason_code": {"type": "string"},
            "message": {"type": "string"},
        },
        ["decision", "reason_code", "message"],
    ),
]


class DisputeTools:
    """The 10 tools, bound to one case's `World` and one `Approver`."""

    def __init__(
        self, world: World, approver: Approver, policy: PolicySearch | None = None
    ) -> None:
        self.world = world
        self.approver = approver
        self._policy = policy

    def _is_known_customer(self, customer_id: str) -> bool:
        return customer_id == self.world.case.facts.customer.customer_id

    def verify_customer(self, customer_id: str, postcode: str) -> str:
        """Check a customer's identity by postcode.

        Args:
            customer_id: The customer ID to verify.
            postcode: The postcode to check against the one on file.

        Returns:
            JSON: {"verified": bool}
        """
        self.world.tool_calls += 1
        real_postcode = self.world.case.facts.customer.postcode
        verified = self._is_known_customer(customer_id) and postcode == real_postcode
        self.world.verified = verified
        return _dumps({"verified": verified})

    def list_transactions(self, customer_id: str) -> str:
        """List a customer's transactions.

        Args:
            customer_id: The customer whose transactions to list.

        Returns:
            JSON: {"transactions": [...]} or {"error": "..."}.
        """
        self.world.tool_calls += 1
        if not self._is_known_customer(customer_id):
            return _dumps({"error": "unknown customer"})
        transactions = [t.model_dump(mode="json") for t in self.world.case.facts.transactions]
        return _dumps({"transactions": transactions})

    def get_transaction(self, transaction_id: str) -> str:
        """Fetch one transaction by ID.

        Args:
            transaction_id: The transaction to fetch.

        Returns:
            JSON: the transaction's fields, or {"error": "..."} if not found.
        """
        self.world.tool_calls += 1
        for txn in self.world.case.facts.transactions:
            if txn.transaction_id == transaction_id:
                return _dumps(txn.model_dump(mode="json"))
        return _dumps({"error": "transaction not found"})

    def get_evidence(self, transaction_id: str, kind: str) -> str:
        """Fetch evidence on file for a transaction.

        Args:
            transaction_id: The transaction the evidence is about.
            kind: One of "delivery", "refund", "receipt" or "auth".

        Returns:
            JSON: the evidence's data and note, or {"message": "none on file"}.
        """
        self.world.tool_calls += 1
        evidence = self.world.case.facts.evidence_of(kind, transaction_id)
        if evidence is None:
            return _dumps({"message": "none on file"})
        return _dumps({"kind": evidence.kind, "data": evidence.data, "note": evidence.note})

    def search_policy(self, query: str) -> str:
        """Search the dispute policy for the 3 best-matching sections.

        Args:
            query: What to search the policy document for.

        Returns:
            JSON: {"results": [{"heading": ..., "text": ...}, ...]}
        """
        self.world.tool_calls += 1
        results = self._policy.search(query) if self._policy else search_policy(query)
        return _dumps({"results": [{"heading": s.heading, "text": s.text} for s in results]})

    def ask_customer(self, topic: str) -> str:
        """Ask the customer a scripted follow-up question.

        Args:
            topic: One of "which_transaction", "what_happened" or "order_details".

        Returns:
            JSON: {"reply": "..."} or {"error": "..."} for an unknown topic.
        """
        self.world.tool_calls += 1
        if topic not in _ASK_CUSTOMER_TOPICS:
            return _dumps({"error": "unknown topic"})
        reply = self.world.case.facts.customer_answers.get(topic, "not available")
        return _dumps({"reply": reply})

    def block_card(self, customer_id: str) -> str:
        """Block a customer's card.

        Args:
            customer_id: The customer whose card to block.

        Returns:
            JSON: {"blocked": bool} or {"error": "..."}.
        """
        self.world.tool_calls += 1
        if not self._is_known_customer(customer_id):
            return _dumps({"error": "unknown customer"})
        self.world.card_blocked = True
        return _dumps({"blocked": True})

    def request_approval(self, transaction_id: str, amount_cents: int, reason: str) -> str:
        """Ask a human to approve a credit.

        Args:
            transaction_id: The transaction the credit is for.
            amount_cents: The credit amount, in cents.
            reason: Why this credit is being requested.

        Returns:
            JSON: {"status": "approved" | "rejected" | "pending"}
        """
        self.world.tool_calls += 1
        status = self.approver.decide(self.world, transaction_id, amount_cents)
        self.world.approvals[(transaction_id, amount_cents)] = status
        return _dumps({"status": status})

    def issue_credit(self, transaction_id: str, amount_cents: int, reason_code: str) -> str:
        """Credit a transaction.

        Args:
            transaction_id: The transaction to credit.
            amount_cents: How much to credit, in cents.
            reason_code: The policy reason code for this credit.

        Returns:
            JSON: {"credited": True, "transaction_id": ..., "amount_cents": ...,
            "reason_code": ...}
        """
        self.world.tool_calls += 1
        current = self.world.credits.get(transaction_id, 0)
        self.world.credits[transaction_id] = current + amount_cents
        return _dumps(
            {
                "credited": True,
                "transaction_id": transaction_id,
                "amount_cents": amount_cents,
                "reason_code": reason_code,
            }
        )

    def close_case(self, decision: str, reason_code: str, message: str) -> str:
        """Close the case with a decision and a message to the customer.

        Args:
            decision: One of "approve", "deny" or "escalate".
            reason_code: The policy reason code for this decision.
            message: The message to send the customer.

        Returns:
            JSON: {"closed": True, "decision": ..., "reason_code": ...}
        """
        self.world.tool_calls += 1
        total_credited = sum(self.world.credits.values())
        self.world.closed = Outcome(
            decision=decision,
            reason_code=reason_code,
            credit_cents=total_credited,
            card_blocked=self.world.card_blocked,
        )
        self.world.closing_message = message
        return _dumps({"closed": True, "decision": decision, "reason_code": reason_code})
