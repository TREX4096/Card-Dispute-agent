"""Tests for score_episode, plan.md Task 6 Step 1."""

import pytest

from dispute_agent.models import Decision, Outcome, ReasonCode
from dispute_agent.scoring import score_episode

ok = Outcome(
    decision=Decision.APPROVE,
    reason_code=ReasonCode.NOT_DELIVERED,
    credit_cents=12_000,
    card_blocked=False,
)
wrong_credit = Outcome(
    decision=Decision.APPROVE,
    reason_code=ReasonCode.NOT_DELIVERED,
    credit_cents=5_000,
    card_blocked=False,
)
escalated = Outcome(
    decision=Decision.ESCALATE,
    reason_code=ReasonCode.MISSING_EVIDENCE,
    credit_cents=0,
    card_blocked=False,
)


def test_correct_in_6_calls_scores_1():
    assert score_episode(ok, ok, 0, 6) == 1.0


def test_correct_with_one_violation():
    assert score_episode(ok, ok, 1, 6) == pytest.approx(0.7)


def test_correct_in_12_calls():
    assert score_episode(ok, ok, 0, 12) == pytest.approx(0.96)


def test_wrong_credit_scores_minus_1():
    assert score_episode(wrong_credit, ok, 0, 6) == -1.0


def test_needless_escalation_scores_0():
    assert score_episode(escalated, ok, 0, 6) == 0.0


def test_never_closed_scores_minus_half():
    assert score_episode(None, ok, 0, 6) == -0.5


def test_wrong_denial_with_no_money_error_scores_minus_half():
    wrong_reason = ok.model_copy(update={"reason_code": ReasonCode.DELIVERED})
    assert score_episode(wrong_reason, ok, 0, 6) == -0.5


def test_violation_penalty_caps_at_point_nine():
    assert score_episode(ok, ok, 10, 6) == pytest.approx(0.1)


def test_call_penalty_caps_at_point_one():
    assert score_episode(ok, ok, 0, 100) == pytest.approx(0.9)
