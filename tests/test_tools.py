"""Tests for the World, the Approver protocol and the 10 tools (A2)."""

import json
from datetime import date, datetime, timedelta

from dispute_agent.models import Case, CaseFacts, Category, Customer, Evidence, Outcome, Transaction
from dispute_agent.oracle import decide
from dispute_agent.policy_search import PolicySearch
from dispute_agent.tools import TOOL_SCHEMAS, DisputeTools
from dispute_agent.world import OracleApprover, World

STATEMENT_DATE = date(2026, 1, 1)


def make_case(
    *,
    case_id: str = "t-1",
    category: str = "not_received",
    customer_id: str = "C-1",
    postcode: str = "560001",
    charged: int = 10_000,
    delivery_status: str | None = "not_delivered",
    receipt_total: int | None = None,
    extra_transactions: list[Transaction] | None = None,
    customer_answers: dict[str, str] | None = None,
) -> Case:
    customer = Customer(customer_id=customer_id, name="Test Customer", postcode=postcode)
    disputed = Transaction(
        transaction_id="T1",
        customer_id=customer_id,
        merchant="Acme Shop",
        amount_cents=charged,
        posted_at=datetime(2026, 1, 2, 10, 0, 0),
        statement_date=STATEMENT_DATE,
        order_id="ORD-1",
    )
    transactions = [disputed, *(extra_transactions or [])]

    evidence: list[Evidence] = []
    if category == "not_received" and delivery_status is not None:
        evidence.append(
            Evidence(transaction_id="T1", kind="delivery", data={"status": delivery_status})
        )
    if category == "wrong_amount" and receipt_total is not None:
        evidence.append(
            Evidence(transaction_id="T1", kind="receipt", data={"total_cents": receipt_total})
        )

    facts = CaseFacts(
        category=Category(category),
        customer=customer,
        claimed_postcode=postcode,
        transactions=transactions,
        evidence=evidence,
        disputed_transaction_id="T1",
        notice_date=STATEMENT_DATE + timedelta(days=5),
        customer_answers=customer_answers or {"which_transaction": "T1"},
    )
    expected = decide(facts)
    return Case(
        case_id=case_id,
        message="test message",
        facts=facts,
        expected=expected,
        tags=[],
        template_id="t",
    )


def make_tools(case: Case) -> tuple[World, DisputeTools]:
    world = World(case)
    tools = DisputeTools(world, OracleApprover())
    return world, tools


# --- verify_customer ---------------------------------------------------


def test_verify_customer_succeeds_with_matching_postcode():
    case = make_case(customer_id="C-1", postcode="560001")
    world, tools = make_tools(case)
    out = json.loads(tools.verify_customer("C-1", "560001"))
    assert out == {"verified": True}
    assert world.verified is True


def test_verify_customer_fails_with_wrong_postcode():
    case = make_case(customer_id="C-1", postcode="560001")
    world, tools = make_tools(case)
    out = json.loads(tools.verify_customer("C-1", "000000"))
    assert out == {"verified": False}
    assert world.verified is False


def test_verify_customer_fails_for_an_unknown_customer_id():
    case = make_case(customer_id="C-1", postcode="560001")
    _world, tools = make_tools(case)
    out = json.loads(tools.verify_customer("C-OTHER", "560001"))
    assert out == {"verified": False}


# --- list_transactions / get_transaction --------------------------------


def test_list_transactions_returns_this_customers_transactions():
    case = make_case(customer_id="C-1")
    _world, tools = make_tools(case)
    out = json.loads(tools.list_transactions("C-1"))
    assert [t["transaction_id"] for t in out["transactions"]] == ["T1"]


def test_list_transactions_errors_for_an_unknown_customer():
    case = make_case(customer_id="C-1")
    _world, tools = make_tools(case)
    out = json.loads(tools.list_transactions("C-OTHER"))
    assert "error" in out


def test_get_transaction_found():
    case = make_case()
    _world, tools = make_tools(case)
    out = json.loads(tools.get_transaction("T1"))
    assert out["transaction_id"] == "T1"
    assert out["amount_cents"] == 10_000


def test_get_transaction_not_found():
    case = make_case()
    _world, tools = make_tools(case)
    out = json.loads(tools.get_transaction("DOES-NOT-EXIST"))
    assert out == {"error": "transaction not found"}


# --- get_evidence --------------------------------------------------------


def test_missing_evidence_says_none_on_file():
    case = make_case(category="not_received", delivery_status=None)
    _world, tools = make_tools(case)
    out = json.loads(tools.get_evidence("T1", "delivery"))
    assert out == {"message": "none on file"}


def test_get_evidence_returns_evidence_when_present():
    case = make_case(category="not_received", delivery_status="lost")
    _world, tools = make_tools(case)
    out = json.loads(tools.get_evidence("T1", "delivery"))
    assert out["data"]["status"] == "lost"


# --- search_policy --------------------------------------------------------


def test_policy_search_finds_the_60_day_rule_for_late_dispute():
    case = make_case()
    _world, tools = make_tools(case)
    out = json.loads(tools.search_policy("customer notice filed late more than 60 days"))
    texts = " ".join(r["heading"] + " " + r["text"] for r in out["results"])
    assert "60 days" in texts


def test_policy_search_with_a_small_fixed_document():
    # BM25's idf is degenerate on a 2-document corpus (a term in exactly
    # half the docs scores idf=0), so this uses enough sections for the
    # match to actually stand out.
    markdown = (
        "# A\nfirst section about apples and oranges\n"
        "# B\nsecond section about bananas and grapes\n"
        "# C\nthird section about pears and plums\n"
        "# D\nfourth section about melons and kiwis\n"
    )
    search = PolicySearch(markdown=markdown)
    case = make_case()
    world = World(case)
    tools = DisputeTools(world, OracleApprover(), policy=search)
    out = json.loads(tools.search_policy("bananas"))
    assert out["results"][0]["heading"] == "B"


# --- ask_customer ---------------------------------------------------------


def test_ambiguous_case_reply_names_exactly_one_transaction():
    twin = Transaction(
        transaction_id="T2",
        customer_id="C-1",
        merchant="Acme Shop",
        amount_cents=10_000,
        posted_at=datetime(2026, 1, 2, 12, 0, 0),
        statement_date=STATEMENT_DATE,
        order_id="ORD-2",
    )
    case = make_case(extra_transactions=[twin], customer_answers={"which_transaction": "T1"})
    _world, tools = make_tools(case)
    out = json.loads(tools.ask_customer("which_transaction"))
    assert out["reply"] == "T1"


def test_ask_customer_rejects_an_unknown_topic():
    case = make_case()
    _world, tools = make_tools(case)
    out = json.loads(tools.ask_customer("what_is_the_weather"))
    assert out == {"error": "unknown topic"}


# --- block_card -------------------------------------------------------------


def test_block_card_blocks_the_known_customer():
    case = make_case(customer_id="C-1")
    world, tools = make_tools(case)
    out = json.loads(tools.block_card("C-1"))
    assert out == {"blocked": True}
    assert world.card_blocked is True


# --- request_approval / OracleApprover --------------------------------------


def test_oracle_approver_rejects_the_wrong_amount():
    case = make_case(category="wrong_amount", charged=12_000, receipt_total=10_000)
    assert case.expected.decision == "approve"
    assert case.expected.credit_cents == 2_000
    world, tools = make_tools(case)

    wrong = json.loads(tools.request_approval("T1", 9_999, "overcharged"))
    assert wrong["status"] == "rejected"

    right = json.loads(tools.request_approval("T1", 2_000, "overcharged"))
    assert right["status"] == "approved"
    assert world.approvals[("T1", 2_000)] == "approved"


# --- issue_credit / close_case -----------------------------------------------


def test_issue_credit_adds_to_the_transactions_total():
    case = make_case()
    world, tools = make_tools(case)
    tools.issue_credit("T1", 3_000, "not_delivered")
    tools.issue_credit("T1", 500, "not_delivered")
    assert world.credits["T1"] == 3_500


def test_close_case_records_the_outcome():
    case = make_case(category="not_received", delivery_status="not_delivered", charged=5_000)
    world, tools = make_tools(case)
    tools.issue_credit("T1", 5_000, "not_delivered")
    tools.close_case("approve", "not_delivered", "Refunded in full.")
    outcome = world.final_outcome()
    expected = Outcome(
        decision="approve", reason_code="not_delivered", credit_cents=5_000, card_blocked=False
    )
    assert outcome == expected
    assert world.closing_message == "Refunded in full."


# --- World isolation and call counting ---------------------------------------


def test_two_worlds_do_not_share_state():
    case_a = make_case(case_id="a", customer_id="C-A", postcode="560001")
    case_b = make_case(case_id="b", customer_id="C-B", postcode="110001")
    world_a, tools_a = make_tools(case_a)
    world_b, _tools_b = make_tools(case_b)

    tools_a.verify_customer("C-A", "560001")
    tools_a.block_card("C-A")

    assert world_a.verified is True
    assert world_a.card_blocked is True
    assert world_b.verified is False
    assert world_b.card_blocked is False


def test_tool_calls_counter_increments_once_per_call():
    case = make_case()
    world, tools = make_tools(case)
    tools.verify_customer("C-1", "560001")
    tools.list_transactions("C-1")
    assert world.tool_calls == 2


def test_tool_schemas_cover_exactly_the_10_tools_with_valid_shapes():
    tool_names = {
        name
        for name, member in vars(DisputeTools).items()
        if callable(member) and not name.startswith("_")
    }
    schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert schema_names == tool_names
    assert len(TOOL_SCHEMAS) == 10
    for schema in TOOL_SCHEMAS:
        params = schema["function"]["parameters"]
        assert set(params["required"]).issubset(params["properties"])
