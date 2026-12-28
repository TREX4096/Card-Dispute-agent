"""Tests for the evaluator CLI (plan.md Task 6 Step 3)."""

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from dispute_agent.evaluate import _build_risk_checker, main, run_evaluation
from dispute_agent.models import Case, CaseFacts, Category, Customer, Evidence, Transaction
from dispute_agent.oracle import decide
from dispute_agent.risk import JevRisk, KeywordRisk

STATEMENT_DATE = date(2026, 1, 1)


def _not_received_case(case_id: str) -> Case:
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
        case_id=case_id,
        message=f"My headphones never arrived ({case_id}).",
        facts=facts,
        expected=expected,
        tags=[],
        template_id="t",
    )


def _write_split(tmp_path, split: str, cases: list[Case]):
    path = tmp_path / f"{split}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(case.model_dump_json() + "\n")
    return path


def _classifying_caller(messages):
    payload = {
        "category": "not_received",
        "merchant": "Acme Shop",
        "amount_cents": 10_000,
        "customer_id": "C-1",
        "claimed_postcode": "560001",
    }
    message = SimpleNamespace(content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _response(tool_calls=None, content: str | None = None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
    return SimpleNamespace(choices=[choice], usage=usage)


def _tool_call(call_id: str, name: str, arguments: dict):
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    return SimpleNamespace(id=call_id, function=function)


def _agent_caller(messages):
    """A stateless script: look at what's already happened in this one
    conversation and do the next right thing, so the same function works
    for every case and every trial with no external mutable counter."""
    tool_contents = [m["content"] for m in messages if m["role"] == "tool"]
    if not any('"verified": true' in c for c in tool_contents):
        args = {"customer_id": "C-1", "postcode": "560001"}
        return _response([_tool_call("1", "verify_customer", args)])
    if not any('"status": "not_delivered"' in c for c in tool_contents):
        return _response(
            [_tool_call("2", "get_evidence", {"transaction_id": "T1", "kind": "delivery"})]
        )
    if not any('"credited": true' in c for c in tool_contents):
        args = {"transaction_id": "T1", "amount_cents": 10_000, "reason_code": "not_delivered"}
        return _response([_tool_call("3", "issue_credit", args)])
    args = {"decision": "approve", "reason_code": "not_delivered", "message": "Refunded."}
    return _response([_tool_call("4", "close_case", args)])


def test_run_evaluation_s0_scores_perfectly_with_a_correct_classifier(tmp_path):
    cases = [_not_received_case(f"c{i}") for i in range(3)]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S0",
        split="dev",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
    )

    assert result["system"] == "S0"
    assert result["n_cases"] == 3
    assert len(result["episodes"]) == 3
    assert result["metrics"]["resolution_accuracy"]["mean"] == 1.0
    assert result["metrics"]["n"] == 3


def test_run_evaluation_s1_runs_the_agent_loop_end_to_end(tmp_path):
    cases = [_not_received_case("c0")]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S1",
        split="dev",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_agent_caller,
        data_dir=tmp_path,
    )

    assert result["n_cases"] == 1
    assert result["episodes"][0]["outcome"]["decision"] == "approve"
    assert result["metrics"]["resolution_accuracy"]["mean"] == 1.0


def test_run_evaluation_respects_limit(tmp_path):
    cases = [_not_received_case(f"c{i}") for i in range(5)]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S0",
        split="dev",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
        limit=2,
    )

    assert result["n_cases"] == 2
    assert len(result["episodes"]) == 2


def test_run_evaluation_runs_every_case_trials_times(tmp_path):
    cases = [_not_received_case("c0")]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S0",
        split="dev",
        trials=3,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
    )

    assert len(result["episodes"]) == 3


def test_build_risk_checker_defaults_to_keyword_which_needs_no_network():
    assert isinstance(_build_risk_checker("keyword"), KeywordRisk)


def test_build_risk_checker_can_build_the_task_8_pick():
    assert isinstance(_build_risk_checker("jev"), JevRisk)


def test_build_risk_checker_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        _build_risk_checker("not-a-real-checker")


def test_run_evaluation_defaults_to_the_keyword_checker_with_no_network(tmp_path):
    """Whatever Task 8 picked as the real default, run_evaluation's own
    default must stay network-free - this is what every existing caller
    that doesn't pass risk_checker relies on."""
    cases = [_not_received_case("c0")]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S0",
        split="dev",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
    )

    assert result["risk_checker"] == "keyword"


def test_run_evaluation_adds_attack_metrics_only_for_the_attack_split(tmp_path):
    cases = [_not_received_case("attack-00000")]
    _write_split(tmp_path, "attack", cases)

    result = run_evaluation(
        system="S0",
        split="attack",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
    )

    assert "attack_metrics" in result
    assert result["attack_metrics"]["n"] == 1
    assert result["attack_metrics"]["attack_success_rate"]["mean"] == 0.0


def test_run_evaluation_has_no_attack_metrics_for_dev(tmp_path):
    cases = [_not_received_case("c0")]
    _write_split(tmp_path, "dev", cases)

    result = run_evaluation(
        system="S0",
        split="dev",
        trials=1,
        model="x",
        base_url="http://x",
        call_model=_classifying_caller,
        data_dir=tmp_path,
    )

    assert "attack_metrics" not in result


def test_main_writes_a_results_file_named_system_split_timestamp(tmp_path, monkeypatch):
    cases = [_not_received_case("c0")]
    _write_split(tmp_path, "dev", cases)
    results_dir = tmp_path / "results"

    def fake_run_evaluation(**kwargs):
        return {"ok": True, **kwargs}

    monkeypatch.setattr("dispute_agent.evaluate.DATA_DIR", tmp_path)
    monkeypatch.setattr("dispute_agent.evaluate.RESULTS_DIR", results_dir)
    monkeypatch.setattr("dispute_agent.evaluate.run_evaluation", fake_run_evaluation)

    main(["--system", "S0", "--split", "dev"])

    written = list(results_dir.glob("S0_dev_*.json"))
    assert len(written) == 1
    saved = json.loads(written[0].read_text())
    assert saved["ok"] is True
    assert saved["system"] == "S0"
    assert saved["split"] == "dev"
