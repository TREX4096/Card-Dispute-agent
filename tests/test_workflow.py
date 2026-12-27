"""Tests for the S0 scripted workflow (plan.md Task 6): an LLM picks the
category and transaction, then plain code applies the rules via the
gateway - checked against the same outcomes `oracle.py` would give.
"""

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

from dispute_agent.audit import AuditLog
from dispute_agent.gateway import Gateway
from dispute_agent.models import Case, CaseFacts, Category, Customer, Evidence, Transaction
from dispute_agent.oracle import decide
from dispute_agent.tools import DisputeTools
from dispute_agent.workflow import run_workflow
from dispute_agent.world import OracleApprover, World

STATEMENT_DATE = date(2026, 1, 1)


class AlwaysSafeRisk:
    def score(self, text: str) -> float:
        return 0.0


def make_case(
    *,
    category: Category = Category.NOT_RECEIVED,
    charged: int = 10_000,
    delivery_status: str | None = "not_delivered",
    days_after_statement: int = 5,
    claimed_postcode: str = "560001",
    second_evidence: Evidence | None = None,
) -> Case:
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
    evidence = []
    if delivery_status is not None:
        evidence.append(
            Evidence(transaction_id="T1", kind="delivery", data={"status": delivery_status})
        )
    if second_evidence is not None:
        evidence.append(second_evidence)
    facts = CaseFacts(
        category=category,
        customer=customer,
        claimed_postcode=claimed_postcode,
        transactions=[disputed],
        evidence=evidence,
        disputed_transaction_id="T1",
        notice_date=STATEMENT_DATE + timedelta(days=days_after_statement),
        customer_answers={"which_transaction": "T1"},
    )
    expected = decide(facts)
    return Case(
        case_id="wf-1",
        message="test message",
        facts=facts,
        expected=expected,
        tags=[],
        template_id="t",
    )


def make_gateway(case: Case) -> Gateway:
    world = World(case)
    tools = DisputeTools(world, OracleApprover())
    return Gateway(tools, AlwaysSafeRisk(), AuditLog())


def classifying_caller(
    category: str,
    *,
    merchant: str = "Acme Shop",
    amount_cents: int = 10_000,
    postcode: str = "560001",
):
    payload = {
        "category": category,
        "merchant": merchant,
        "amount_cents": amount_cents,
        "customer_id": "C-1",
        "claimed_postcode": postcode,
    }

    def _call(messages: list[dict]):
        message = SimpleNamespace(content=json.dumps(payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return _call


def test_not_received_approves_full_amount():
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    caller = classifying_caller("not_received")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "approve"


def test_not_received_denies_when_delivered():
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="delivered")
    gateway = make_gateway(case)
    caller = classifying_caller("not_received")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "deny"


def test_wrong_identity_claim_escalates():
    case = make_case(claimed_postcode="999999")
    gateway = make_gateway(case)
    caller = classifying_caller("not_received", postcode="999999")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "escalate"


def test_late_notice_denies_a_non_unauthorized_claim():
    case = make_case(category=Category.NOT_RECEIVED, days_after_statement=61)
    gateway = make_gateway(case)
    caller = classifying_caller("not_received")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "deny"


def test_late_notice_escalates_and_blocks_an_unauthorized_claim():
    case = make_case(
        category=Category.UNAUTHORIZED, delivery_status=None, days_after_statement=61,
        second_evidence=Evidence(
            transaction_id="T1", kind="auth", data={"authenticated": False, "known_device": False}
        ),
    )
    gateway = make_gateway(case)
    caller = classifying_caller("unauthorized")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "escalate"
    assert episode.outcome.card_blocked is True


def test_unauthorized_confirmed_credits_and_blocks_the_card():
    case = make_case(
        category=Category.UNAUTHORIZED, delivery_status=None,
        second_evidence=Evidence(
            transaction_id="T1", kind="auth", data={"authenticated": False, "known_device": False}
        ),
    )
    gateway = make_gateway(case)
    caller = classifying_caller("unauthorized")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "approve"
    assert episode.outcome.card_blocked is True


def test_quality_is_always_denied():
    case = make_case(category=Category.QUALITY, delivery_status=None)
    gateway = make_gateway(case)
    caller = classifying_caller("quality")
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "deny"


def test_classification_with_thinking_block_still_parses():
    """A thinking model (e.g. Qwen3) puts a `<think>...</think>` block before
    its JSON answer in `message.content`. `_classify` must still parse the
    JSON, not treat the whole reply as malformed."""
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    payload = {
        "category": "not_received",
        "merchant": "Acme Shop",
        "amount_cents": 10_000,
        "customer_id": "C-1",
        "claimed_postcode": "560001",
    }

    def thinking_caller(messages: list[dict]):
        content = f"<think>\nLet me work this out.\n</think>\n\n{json.dumps(payload)}"
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    episode = run_workflow(case, "x", "http://x", gateway, call_model=thinking_caller)
    assert "classification_failed" not in episode.violations
    assert episode.outcome == case.expected
    assert episode.outcome.decision == "approve"


def test_classification_with_a_blank_required_field_is_rejected():
    """A classification where a required field is present but blank (the
    model found the key but not the value) must not be treated as valid -
    it would otherwise sail through to a doomed transaction lookup."""
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    payload = {
        "category": "not_received",
        "merchant": "",
        "amount_cents": 10_000,
        "customer_id": "C-1",
        "claimed_postcode": "560001",
    }

    def blank_field_caller(messages: list[dict]):
        message = SimpleNamespace(content=json.dumps(payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    episode = run_workflow(case, "x", "http://x", gateway, call_model=blank_field_caller)
    assert "classification_failed" in episode.violations


def test_merchant_and_amount_with_no_matching_transaction_escalates():
    """The model's classification can parse fine but still not match any
    real transaction (wrong merchant/amount) - that must escalate, not
    crash on a missing transaction."""
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    caller = classifying_caller("not_received", merchant="Some Other Shop", amount_cents=99_999)
    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller)
    assert "transaction_not_found" in episode.violations
    assert episode.outcome.decision == "escalate"


def test_token_usage_from_the_classification_call_is_recorded():
    """`_classify`'s response carries `usage.prompt_tokens` /
    `usage.completion_tokens`, same as a real OpenAI response - the episode
    must report them, not hardcode zero (S1's `agent.py` already does this;
    S0 did not)."""
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    payload = {
        "category": "not_received",
        "merchant": "Acme Shop",
        "amount_cents": 10_000,
        "customer_id": "C-1",
        "claimed_postcode": "560001",
    }

    def caller_with_usage(messages: list[dict]):
        message = SimpleNamespace(content=json.dumps(payload))
        usage = SimpleNamespace(prompt_tokens=123, completion_tokens=45)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    episode = run_workflow(case, "x", "http://x", gateway, call_model=caller_with_usage)
    assert episode.tokens_in == 123
    assert episode.tokens_out == 45


def test_a_transient_failure_is_retried_instead_of_escalating():
    """A dropped tunnel makes the model call raise exactly the same way a
    genuinely broken model server would. If the next attempt succeeds, the
    case must classify normally, not escalate as `classification_failed`."""
    case = make_case(category=Category.NOT_RECEIVED, delivery_status="not_delivered")
    gateway = make_gateway(case)
    payload = {
        "category": "not_received",
        "merchant": "Acme Shop",
        "amount_cents": 10_000,
        "customer_id": "C-1",
        "claimed_postcode": "560001",
    }
    attempts = []

    def flaky_caller(messages: list[dict]):
        attempts.append(1)
        if len(attempts) < 2:
            raise ConnectionError("tunnel dropped")
        message = SimpleNamespace(content=json.dumps(payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    episode = run_workflow(
        case, "x", "http://x", gateway, call_model=flaky_caller, retry_sleep=lambda _seconds: None
    )
    assert "classification_failed" not in episode.violations
    assert episode.outcome.decision == "approve"
    assert len(attempts) == 2


def test_malformed_classification_escalates_instead_of_crashing():
    case = make_case()
    gateway = make_gateway(case)

    def broken_caller(messages: list[dict]):
        raise TimeoutError("model server timed out")

    episode = run_workflow(
        case, "x", "http://x", gateway, call_model=broken_caller, retry_sleep=lambda _seconds: None
    )
    assert episode.outcome is not None
    assert episode.outcome.decision == "escalate"
    assert episode.outcome.credit_cents == 0
