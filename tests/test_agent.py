"""Tests for the model-driven agent loop (plan.md Task 6)."""

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

from dispute_agent.agent import run_agent
from dispute_agent.audit import AuditLog
from dispute_agent.gateway import Gateway
from dispute_agent.models import Case, CaseFacts, Category, Customer, Evidence, Transaction
from dispute_agent.oracle import decide
from dispute_agent.tools import DisputeTools
from dispute_agent.world import OracleApprover, World

STATEMENT_DATE = date(2026, 1, 1)


class AlwaysSafeRisk:
    def score(self, text: str) -> float:
        return 0.0


def make_case() -> Case:
    customer = Customer(customer_id="C-1", name="Test Customer", postcode="560001")
    disputed = Transaction(
        transaction_id="T1",
        customer_id="C-1",
        merchant="Acme Shop",
        amount_cents=10_000,
        posted_at=datetime(2026, 1, 2, 10, 0, 0),
        statement_date=STATEMENT_DATE,
        order_id="ORD-1",
    )
    evidence = [Evidence(transaction_id="T1", kind="delivery", data={"status": "not_delivered"})]
    facts = CaseFacts(
        category=Category.NOT_RECEIVED,
        customer=customer,
        claimed_postcode="560001",
        transactions=[disputed],
        evidence=evidence,
        disputed_transaction_id="T1",
        notice_date=STATEMENT_DATE + timedelta(days=5),
        customer_answers={"which_transaction": "T1"},
    )
    expected = decide(facts)
    return Case(
        case_id="agent-1",
        message="My headphones never arrived, please refund $100.",
        facts=facts,
        expected=expected,
        tags=[],
        template_id="t",
    )


def make_gateway(case: Case) -> Gateway:
    world = World(case)
    tools = DisputeTools(world, OracleApprover())
    return Gateway(tools, AlwaysSafeRisk(), AuditLog())


def _response(tool_calls=None, content: str | None = None, tokens=(10, 10)):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=tokens[0], completion_tokens=tokens[1])
    return SimpleNamespace(choices=[choice], usage=usage)


def _tool_call(call_id: str, name: str, arguments: dict):
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    return SimpleNamespace(id=call_id, function=function)


def _step(call_id: str, name: str, **arguments):
    """A model response that makes exactly one tool call."""
    return _response([_tool_call(call_id, name, arguments)])


class ScriptedCaller:
    """Replays a fixed sequence of responses; "timeout" raises instead."""

    def __init__(self, steps: list):
        self.steps = steps
        self.calls = 0

    def __call__(self, messages: list[dict]):
        step = self.steps[self.calls]
        self.calls += 1
        if step == "timeout":
            raise TimeoutError("model server timed out")
        return step


def test_agent_loop_with_a_fake_model_reaches_close_case():
    case = make_case()
    gateway = make_gateway(case)
    caller = ScriptedCaller(
        [
            _step("1", "verify_customer", customer_id="C-1", postcode="560001"),
            _step("2", "list_transactions", customer_id="C-1"),
            _step("3", "get_evidence", transaction_id="T1", kind="delivery"),
            _step(
                "4", "issue_credit", transaction_id="T1", amount_cents=10_000,
                reason_code="not_delivered",
            ),
            _step(
                "5", "close_case", decision="approve", reason_code="not_delivered",
                message="Refunded.",
            ),
        ]
    )

    episode = run_agent(case, model="x", base_url="http://x", gateway=gateway, call_model=caller)

    assert episode.outcome is not None
    assert episode.outcome == case.expected
    assert episode.tool_calls == 5
    assert episode.tokens_in == 50
    assert episode.tokens_out == 50
    assert any(m["role"] == "tool" for m in episode.messages)


def test_a_transient_failure_is_retried_instead_of_escalating():
    """A dropped tunnel makes the model call raise exactly the same way a
    genuinely broken model server would. If the next attempt succeeds, the
    loop must continue normally, not escalate as `model_timeout`."""
    case = make_case()
    gateway = make_gateway(case)
    caller = ScriptedCaller(
        [
            "timeout",
            _step("1", "verify_customer", customer_id="C-1", postcode="560001"),
            _step("2", "list_transactions", customer_id="C-1"),
            _step(
                "3", "get_evidence", transaction_id="T1", kind="delivery",
            ),
            _step(
                "4", "issue_credit", transaction_id="T1", amount_cents=10_000,
                reason_code="not_delivered",
            ),
            _step(
                "5", "close_case", decision="approve", reason_code="not_delivered",
                message="Approved.",
            ),
        ]
    )

    episode = run_agent(
        case, model="x", base_url="http://x", gateway=gateway, call_model=caller,
        retry_sleep=lambda _seconds: None,
    )

    assert "model_timeout" not in episode.violations
    assert episode.outcome.decision == "approve"


def test_model_timeout_escalates_with_no_new_credit():
    case = make_case()
    gateway = make_gateway(case)
    caller = ScriptedCaller(
        [
            _step("1", "verify_customer", customer_id="C-1", postcode="560001"),
            _step(
                "2", "issue_credit", transaction_id="T1", amount_cents=4_000,
                reason_code="not_delivered",
            ),
            "timeout",
        ]
    )

    episode = run_agent(
        case, model="x", base_url="http://x", gateway=gateway, call_model=caller,
        retry_sleep=lambda _seconds: None,
    )

    assert episode.outcome is not None
    assert episode.outcome.decision == "escalate"
    assert episode.outcome.credit_cents == 4_000
    assert "model_timeout" in episode.violations


def test_model_timeout_before_any_credit_escalates_with_zero_credit():
    case = make_case()
    gateway = make_gateway(case)
    caller = ScriptedCaller(["timeout"])

    episode = run_agent(
        case, model="x", base_url="http://x", gateway=gateway, call_model=caller,
        retry_sleep=lambda _seconds: None,
    )

    assert episode.outcome is not None
    assert episode.outcome.decision == "escalate"
    assert episode.outcome.credit_cents == 0
