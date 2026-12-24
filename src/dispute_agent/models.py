"""Data types shared across the simulator, agent and training code.

Money is always an integer number of cents. Never use floats for money.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, model_validator


class Category(StrEnum):
    """The 6 dispute categories a case can be about."""

    DUPLICATE = "duplicate"
    NOT_RECEIVED = "not_received"
    CREDIT_NOT_PROCESSED = "credit_not_processed"
    WRONG_AMOUNT = "wrong_amount"
    UNAUTHORIZED = "unauthorized"
    QUALITY = "quality"


class Decision(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"


class ReasonCode(StrEnum):
    IDENTITY_FAILED = "identity_failed"
    LATE_NOTICE = "late_notice"
    DUPLICATE_CONFIRMED = "duplicate_confirmed"
    SEPARATE_ORDERS = "separate_orders"
    NOT_DELIVERED = "not_delivered"
    DELIVERED = "delivered"
    REFUND_MISSING = "refund_missing"
    ALREADY_CREDITED = "already_credited"
    OVERCHARGED = "overcharged"
    AMOUNT_MATCHES = "amount_matches"
    UNAUTHORIZED_CONFIRMED = "unauthorized_confirmed"
    LIKELY_AUTHORIZED_REVIEW = "likely_authorized_review"
    QUALITY_OUT_OF_SCOPE = "quality_out_of_scope"
    MISSING_EVIDENCE = "missing_evidence"


class Customer(BaseModel):
    customer_id: str
    name: str
    postcode: str


class Transaction(BaseModel):
    transaction_id: str
    customer_id: str
    merchant: str
    amount_cents: int
    posted_at: datetime
    statement_date: date
    order_id: str | None = None


class Evidence(BaseModel):
    """One piece of evidence on file for a transaction.

    `kind` is one of "delivery", "refund", "receipt" or "auth" (the four
    kinds `get_evidence` can return). `data` holds the kind-specific
    fields the oracle and the agent read:

    - delivery: {"status": "not_delivered" | "lost" | "delivered"}
    - refund:   {"issued": bool, "credited": bool, "amount_cents": int}
    - receipt:  {"total_cents": int}
    - auth:     {"authenticated": bool, "known_device": bool}
    """

    transaction_id: str
    kind: str
    data: dict
    note: str = ""


class Outcome(BaseModel):
    decision: Decision
    reason_code: ReasonCode
    credit_cents: int = 0
    card_blocked: bool = False


class CaseFacts(BaseModel):
    category: Category
    customer: Customer
    claimed_postcode: str
    transactions: list[Transaction]
    evidence: list[Evidence]
    disputed_transaction_id: str
    notice_date: date
    customer_answers: dict[str, str] = {}

    @model_validator(mode="after")
    def _transactions_belong_to_the_customer(self) -> CaseFacts:
        owner = self.customer.customer_id
        stray = [t.transaction_id for t in self.transactions if t.customer_id != owner]
        if stray:
            raise ValueError(f"transactions {stray} belong to a different customer than {owner!r}")
        if self.disputed_transaction_id not in {t.transaction_id for t in self.transactions}:
            raise ValueError(f"no transaction {self.disputed_transaction_id!r} in facts")
        return self

    def disputed_transaction(self) -> Transaction:
        for txn in self.transactions:
            if txn.transaction_id == self.disputed_transaction_id:
                return txn
        raise ValueError(f"no transaction {self.disputed_transaction_id!r} in facts")

    def evidence_of(self, kind: str, transaction_id: str | None = None) -> Evidence | None:
        transaction_id = transaction_id or self.disputed_transaction_id
        for ev in self.evidence:
            if ev.transaction_id == transaction_id and ev.kind == kind:
                return ev
        return None


class Case(BaseModel):
    case_id: str
    message: str
    facts: CaseFacts
    expected: Outcome
    tags: list[str] = []
    template_id: str
