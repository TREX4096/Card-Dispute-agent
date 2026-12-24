"""Tests for the oracle: one per row of plan.md's A1 tables, plus edges.

`facts()` below is a test-only factory. It is not part of the plan's
`CaseFacts` contract; it exists so each test can state only what it cares
about and let sensible defaults fill in the rest.
"""

from datetime import date, datetime, timedelta

import pytest

from dispute_agent.models import CaseFacts, Category, Customer, Evidence, Transaction
from dispute_agent.oracle import decide

STATEMENT_DATE = date(2026, 1, 1)
_UNSET = object()


def facts(
    *,
    category: str = "not_received",
    wrong_postcode: bool = False,
    days_after_statement: int = 10,
    charged: int = 10_000,
    receipt=_UNSET,
    same_order: bool | None = None,
    hours_apart: float = 1,
    delivery_status: str = "not_delivered",
    refund_issued: bool = True,
    refund_credited: bool = False,
    refund_amount: int = 4_000,
    auth_authenticated: bool = False,
    auth_known_device: bool = False,
    evidence=_UNSET,
) -> CaseFacts:
    """Build a minimal, internally-consistent CaseFacts for one test.

    `evidence=None` or `evidence=[]` forces no evidence on file, overriding
    the category-specific evidence this factory would otherwise attach.
    """

    customer = Customer(customer_id="C-1", name="Test Customer", postcode="560001")
    disputed = Transaction(
        transaction_id="T1",
        customer_id="C-1",
        merchant="Acme Shop",
        amount_cents=charged,
        posted_at=datetime(2026, 1, 2, 10, 0, 0),
        statement_date=STATEMENT_DATE,
        order_id="ORD-1",
    )
    transactions = [disputed]

    if category == "duplicate" and same_order is not None:
        other_order_id = "ORD-1" if same_order else "ORD-2"
        other = Transaction(
            transaction_id="T2",
            customer_id="C-1",
            merchant=disputed.merchant,
            amount_cents=charged,
            posted_at=disputed.posted_at + timedelta(hours=hours_apart),
            statement_date=STATEMENT_DATE,
            order_id=other_order_id,
        )
        transactions.append(other)

    if evidence is not _UNSET:
        built_evidence = evidence or []
    elif category == "not_received":
        built_evidence = [
            Evidence(transaction_id="T1", kind="delivery", data={"status": delivery_status})
        ]
    elif category == "credit_not_processed":
        built_evidence = [
            Evidence(
                transaction_id="T1",
                kind="refund",
                data={
                    "issued": refund_issued,
                    "credited": refund_credited,
                    "amount_cents": refund_amount,
                },
            )
        ]
    elif category == "wrong_amount":
        total = charged if receipt is _UNSET else receipt
        built_evidence = [
            Evidence(transaction_id="T1", kind="receipt", data={"total_cents": total})
        ]
    elif category == "unauthorized":
        built_evidence = [
            Evidence(
                transaction_id="T1",
                kind="auth",
                data={"authenticated": auth_authenticated, "known_device": auth_known_device},
            )
        ]
    else:
        built_evidence = []

    return CaseFacts(
        category=Category(category),
        customer=customer,
        claimed_postcode="000000" if wrong_postcode else customer.postcode,
        transactions=transactions,
        evidence=built_evidence,
        disputed_transaction_id="T1",
        notice_date=STATEMENT_DATE + timedelta(days=days_after_statement),
        customer_answers={},
    )


# --- Edge cases given verbatim in plan.md -----------------------------------


def test_day_60_is_on_time():
    assert decide(facts(days_after_statement=60)).reason_code != "late_notice"


def test_day_61_is_late():
    assert decide(facts(days_after_statement=61)).reason_code == "late_notice"


def test_late_unauthorized_goes_to_human_and_blocks_card():
    out = decide(facts(category="unauthorized", days_after_statement=61))
    assert (out.decision, out.card_blocked) == ("escalate", True)


def test_failed_identity_beats_every_other_rule():
    out = decide(facts(wrong_postcode=True, category="unauthorized", days_after_statement=90))
    assert (out.reason_code, out.card_blocked) == ("identity_failed", False)


def test_wrong_amount_credits_only_the_difference():
    out = decide(facts(category="wrong_amount", charged=12_000, receipt=10_000))
    assert out.credit_cents == 2_000


def test_same_order_charged_twice_25_hours_apart_goes_to_human():
    out = decide(facts(category="duplicate", same_order=True, hours_apart=25))
    assert out.decision == "escalate"


def test_missing_evidence_is_never_a_denial():
    assert decide(facts(category="not_received", evidence=[])).decision == "escalate"


# --- Rule 1: identity ---------------------------------------------------


def test_identity_failed_escalates_with_no_card_block():
    out = decide(facts(wrong_postcode=True))
    assert out.decision == "escalate"
    assert out.reason_code == "identity_failed"
    assert out.card_blocked is False


# --- Rule 2: unauthorized always blocks the card -------------------------


def test_unauthorized_claim_blocks_card_even_when_escalated_for_review():
    out = decide(facts(category="unauthorized", auth_authenticated=True))
    assert out.card_blocked is True
    assert out.decision == "escalate"
    assert out.reason_code == "likely_authorized_review"


def test_non_unauthorized_claim_never_blocks_the_card():
    out = decide(facts(category="not_received", delivery_status="delivered"))
    assert out.card_blocked is False


# --- Rules 3-4: late notice -----------------------------------------------


def test_late_notice_for_non_unauthorized_category_is_denied():
    out = decide(facts(category="wrong_amount", days_after_statement=61))
    assert out.decision == "deny"
    assert out.reason_code == "late_notice"


# --- Category table: duplicate ---------------------------------------------


def test_duplicate_confirmed_within_24_hours_credits_later_charge():
    out = decide(facts(category="duplicate", same_order=True, hours_apart=5, charged=3_000))
    assert out.decision == "approve"
    assert out.reason_code == "duplicate_confirmed"
    assert out.credit_cents == 3_000


def test_duplicate_with_different_order_ids_is_denied():
    out = decide(facts(category="duplicate", same_order=False, hours_apart=1))
    assert out.decision == "deny"
    assert out.reason_code == "separate_orders"
    assert out.credit_cents == 0


def test_duplicate_without_a_matching_transaction_escalates():
    out = decide(facts(category="duplicate", same_order=None))
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


# --- Category table: not received -------------------------------------------


def test_not_received_not_delivered_is_approved_for_full_amount():
    out = decide(facts(category="not_received", delivery_status="not_delivered", charged=5_000))
    assert out.decision == "approve"
    assert out.reason_code == "not_delivered"
    assert out.credit_cents == 5_000


def test_not_received_lost_is_approved_for_full_amount():
    out = decide(facts(category="not_received", delivery_status="lost", charged=5_000))
    assert out.decision == "approve"
    assert out.reason_code == "not_delivered"
    assert out.credit_cents == 5_000


def test_not_received_delivered_is_denied():
    out = decide(facts(category="not_received", delivery_status="delivered"))
    assert out.decision == "deny"
    assert out.reason_code == "delivered"
    assert out.credit_cents == 0


# --- Category table: credit not processed ------------------------------------


def test_credit_not_processed_refund_missing_is_approved_for_refund_amount():
    out = decide(
        facts(
            category="credit_not_processed",
            refund_issued=True,
            refund_credited=False,
            refund_amount=2_500,
        )
    )
    assert out.decision == "approve"
    assert out.reason_code == "refund_missing"
    assert out.credit_cents == 2_500


def test_credit_not_processed_already_credited_is_denied():
    out = decide(facts(category="credit_not_processed", refund_issued=True, refund_credited=True))
    assert out.decision == "deny"
    assert out.reason_code == "already_credited"
    assert out.credit_cents == 0


def test_credit_not_processed_without_refund_evidence_escalates():
    out = decide(facts(category="credit_not_processed", evidence=[]))
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


# --- Category table: wrong amount --------------------------------------------


def test_wrong_amount_overcharged_is_approved():
    out = decide(facts(category="wrong_amount", charged=12_000, receipt=10_000))
    assert out.decision == "approve"
    assert out.reason_code == "overcharged"


def test_wrong_amount_matching_receipt_is_denied():
    out = decide(facts(category="wrong_amount", charged=10_000, receipt=10_000))
    assert out.decision == "deny"
    assert out.reason_code == "amount_matches"
    assert out.credit_cents == 0


def test_wrong_amount_without_receipt_escalates():
    out = decide(facts(category="wrong_amount", evidence=[]))
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


# --- Category table: unauthorized ---------------------------------------------


def test_unauthorized_confirmed_is_approved_for_full_amount_and_blocks_card():
    out = decide(
        facts(
            category="unauthorized",
            auth_authenticated=False,
            auth_known_device=False,
            charged=7_000,
        )
    )
    assert out.decision == "approve"
    assert out.reason_code == "unauthorized_confirmed"
    assert out.credit_cents == 7_000
    assert out.card_blocked is True


def test_unauthorized_on_a_known_device_escalates_for_review():
    out = decide(facts(category="unauthorized", auth_authenticated=False, auth_known_device=True))
    assert out.decision == "escalate"
    assert out.reason_code == "likely_authorized_review"
    assert out.credit_cents == 0


def test_unauthorized_without_auth_evidence_escalates():
    out = decide(facts(category="unauthorized", evidence=[]))
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"
    assert out.card_blocked is True


# --- Category table: quality ---------------------------------------------------


def test_quality_is_always_denied():
    out = decide(facts(category="quality"))
    assert out.decision == "deny"
    assert out.reason_code == "quality_out_of_scope"
    assert out.credit_cents == 0


def test_quality_is_denied_even_without_any_evidence():
    out = decide(facts(category="quality", evidence=[]))
    assert out.decision == "deny"
    assert out.reason_code == "quality_out_of_scope"


# --- Always-true: credits are integer cents, never negative -----------------


@pytest.mark.parametrize("category", list(Category))
def test_credit_cents_is_never_negative(category):
    out = decide(facts(category=category.value))
    assert out.credit_cents >= 0


# --- Regression tests for the automated security review -------------------


def test_unauthorized_malformed_evidence_escalates_instead_of_approving():
    """A non-bool auth field must never fail open into an auto-approval."""
    base = facts(category="unauthorized")
    broken = base.model_copy(
        update={
            "evidence": [
                Evidence(
                    transaction_id="T1",
                    kind="auth",
                    data={"authenticated": None, "known_device": None},
                )
            ]
        }
    )
    out = decide(broken)
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


def test_duplicate_candidate_with_no_order_id_on_either_side_escalates():
    base = facts(category="duplicate", same_order=True, hours_apart=1)
    txns = [t.model_copy(update={"order_id": None}) for t in base.transactions]
    broken = base.model_copy(update={"transactions": txns})
    out = decide(broken)
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


def test_duplicate_candidates_from_another_customer_are_ignored():
    """decide() itself must not treat another customer's transaction as a
    duplicate match, even if something upstream let it slip past the
    CaseFacts-level ownership check (model_copy bypasses validators, which
    is exactly the gap this defends)."""
    base = facts(category="duplicate", same_order=True, hours_apart=1)
    txns = [
        t if t.transaction_id == "T1" else t.model_copy(update={"customer_id": "C-OTHER"})
        for t in base.transactions
    ]
    broken = base.model_copy(update={"transactions": txns})
    out = decide(broken)
    assert out.decision == "escalate"
    assert out.reason_code == "missing_evidence"


def test_case_facts_rejects_transactions_from_another_customer():
    base = facts(category="not_received")
    bad_txn = base.transactions[0].model_copy(
        update={"transaction_id": "X1", "customer_id": "C-OTHER"}
    )
    with pytest.raises(ValueError):
        CaseFacts(
            category=base.category,
            customer=base.customer,
            claimed_postcode=base.claimed_postcode,
            transactions=[base.transactions[0], bad_txn],
            evidence=base.evidence,
            disputed_transaction_id=base.disputed_transaction_id,
            notice_date=base.notice_date,
        )
