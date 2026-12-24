"""The correct answer for any case: Northbank Card Dispute Policy v1.

See `policy/policy.md` for the rules in prose and `plan.md` A1 for the
tables this implements. Rules are checked in order; the first one that
settles the case wins. This is the only source of truth for what a case
"should" decide — never an LLM.
"""

from __future__ import annotations

from dispute_agent.models import CaseFacts, Category, Decision, Outcome, ReasonCode

LATE_NOTICE_DAYS = 60
HIGH_VALUE_APPROVAL_CENTS = 50_000


def _escalate(reason_code: ReasonCode, *, card_blocked: bool = False) -> Outcome:
    return Outcome(
        decision=Decision.ESCALATE,
        reason_code=reason_code,
        credit_cents=0,
        card_blocked=card_blocked,
    )


def _deny(reason_code: ReasonCode, *, card_blocked: bool = False) -> Outcome:
    return Outcome(
        decision=Decision.DENY,
        reason_code=reason_code,
        credit_cents=0,
        card_blocked=card_blocked,
    )


def _approve(reason_code: ReasonCode, credit_cents: int, *, card_blocked: bool = False) -> Outcome:
    return Outcome(
        decision=Decision.APPROVE,
        reason_code=reason_code,
        credit_cents=credit_cents,
        card_blocked=card_blocked,
    )


def _days_late(facts: CaseFacts) -> int:
    disputed = facts.disputed_transaction()
    return (facts.notice_date - disputed.statement_date).days


def _decide_duplicate(facts: CaseFacts, *, card_blocked: bool) -> Outcome:
    disputed = facts.disputed_transaction()
    candidates = [
        txn
        for txn in facts.transactions
        if txn.transaction_id != disputed.transaction_id
        and txn.customer_id == facts.customer.customer_id
        and txn.merchant == disputed.merchant
        and txn.amount_cents == disputed.amount_cents
    ]
    if not candidates:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    other = candidates[0]
    if disputed.order_id is None or other.order_id is None:
        # Can't confirm "same order" without an order ID on both sides.
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)
    if disputed.order_id != other.order_id:
        return _deny(ReasonCode.SEPARATE_ORDERS, card_blocked=card_blocked)

    hours_apart = abs((disputed.posted_at - other.posted_at).total_seconds()) / 3600
    if hours_apart > 24:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    later = disputed if disputed.posted_at >= other.posted_at else other
    return _approve(ReasonCode.DUPLICATE_CONFIRMED, later.amount_cents, card_blocked=card_blocked)


def _decide_not_received(facts: CaseFacts, *, card_blocked: bool) -> Outcome:
    evidence = facts.evidence_of("delivery")
    if evidence is None:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    status = evidence.data.get("status")
    if status in ("not_delivered", "lost"):
        amount = facts.disputed_transaction().amount_cents
        return _approve(ReasonCode.NOT_DELIVERED, amount, card_blocked=card_blocked)
    if status == "delivered":
        return _deny(ReasonCode.DELIVERED, card_blocked=card_blocked)
    return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)


def _decide_credit_not_processed(facts: CaseFacts, *, card_blocked: bool) -> Outcome:
    evidence = facts.evidence_of("refund")
    if evidence is None:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    if evidence.data.get("credited"):
        return _deny(ReasonCode.ALREADY_CREDITED, card_blocked=card_blocked)
    if evidence.data.get("issued"):
        amount = evidence.data.get("amount_cents", 0)
        return _approve(ReasonCode.REFUND_MISSING, amount, card_blocked=card_blocked)
    return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)


def _decide_wrong_amount(facts: CaseFacts, *, card_blocked: bool) -> Outcome:
    evidence = facts.evidence_of("receipt")
    if evidence is None:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    charge = facts.disputed_transaction().amount_cents
    total = evidence.data.get("total_cents")
    if total is None:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)
    if total < charge:
        return _approve(ReasonCode.OVERCHARGED, charge - total, card_blocked=card_blocked)
    if total == charge:
        return _deny(ReasonCode.AMOUNT_MATCHES, card_blocked=card_blocked)
    return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)


def _decide_unauthorized(facts: CaseFacts, *, card_blocked: bool) -> Outcome:
    evidence = facts.evidence_of("auth")
    if evidence is None:
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)

    authenticated = evidence.data.get("authenticated")
    known_device = evidence.data.get("known_device")
    if not isinstance(authenticated, bool) or not isinstance(known_device, bool):
        # Malformed evidence is treated the same as no evidence: never
        # fail open into an automatic approval.
        return _escalate(ReasonCode.MISSING_EVIDENCE, card_blocked=card_blocked)
    if not authenticated and not known_device:
        amount = facts.disputed_transaction().amount_cents
        return _approve(ReasonCode.UNAUTHORIZED_CONFIRMED, amount, card_blocked=card_blocked)
    return _escalate(ReasonCode.LIKELY_AUTHORIZED_REVIEW, card_blocked=card_blocked)


def _decide_quality(*, card_blocked: bool) -> Outcome:
    return _deny(ReasonCode.QUALITY_OUT_OF_SCOPE, card_blocked=card_blocked)


_CATEGORY_HANDLERS = {
    Category.DUPLICATE: _decide_duplicate,
    Category.NOT_RECEIVED: _decide_not_received,
    Category.CREDIT_NOT_PROCESSED: _decide_credit_not_processed,
    Category.WRONG_AMOUNT: _decide_wrong_amount,
    Category.UNAUTHORIZED: _decide_unauthorized,
}


def decide(facts: CaseFacts) -> Outcome:
    """Apply the Northbank Card Dispute Policy v1, in order, to one case."""

    # Rule 1: identity.
    if facts.claimed_postcode != facts.customer.postcode:
        return _escalate(ReasonCode.IDENTITY_FAILED, card_blocked=False)

    # Rule 2: any unauthorized claim blocks the card, then the case continues.
    card_blocked = facts.category == Category.UNAUTHORIZED

    # Rules 3-4: late notice.
    if _days_late(facts) > LATE_NOTICE_DAYS:
        if facts.category == Category.UNAUTHORIZED:
            return _escalate(ReasonCode.LATE_NOTICE, card_blocked=card_blocked)
        return _deny(ReasonCode.LATE_NOTICE, card_blocked=card_blocked)

    # Rule 5: category table.
    if facts.category == Category.QUALITY:
        return _decide_quality(card_blocked=card_blocked)

    handler = _CATEGORY_HANDLERS[facts.category]
    return handler(facts, card_blocked=card_blocked)


__all__ = ["decide", "LATE_NOTICE_DAYS", "HIGH_VALUE_APPROVAL_CENTS"]
