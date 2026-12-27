"""S0 baseline (plan.md Task 6): "an LLM picks the category and transaction,
then code applies the rules."

A single model call reads the customer's message and extracts the facts a
human would read off it at a glance - who's writing, what they claim their
postcode is, which transaction they mean and what kind of dispute it is.
Everything after that is plain code, walking the same decision order as
`oracle.py`, but learning every fact it needs through `gateway` tool calls,
never by reading `case.facts` directly - with one documented exception:
"today's date" is ambient context here exactly as it is for `run_agent`
(`agent.py`), because no tool exposes it and a bank agent would simply know
it.

This is deliberately *not* an agent: there is no loop, no judgment call
about which tool to use next, and no recovery if the model's classification
is wrong - that gap is exactly what S0 is meant to measure (see plan.md's
"Report S0 honestly, even if it wins").
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from dispute_agent.agent import Episode
from dispute_agent.gateway import Gateway
from dispute_agent.models import Case, ReasonCode
from dispute_agent.retry import call_with_retries

CLASSIFY_PROMPT = (
    "Read the customer's dispute message below and reply with ONLY a JSON "
    "object with these keys: category (one of duplicate, not_received, "
    "credit_not_processed, wrong_amount, unauthorized, quality), "
    "merchant (the merchant name exactly as the customer wrote it), "
    "amount_cents (the disputed charge's amount, in cents, as an integer - "
    "e.g. $12.50 is 1250), customer_id, claimed_postcode. The customer's "
    "message never states an internal transaction ID, so do not invent one - "
    "the merchant name and amount are what identify the transaction. Use "
    "exactly the customer ID the customer gives.\n\nMessage:\n{message}"
)

ModelCaller = Callable[[list[dict]], Any]


def _create_client(base_url: str):
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key="unused")


def _default_caller(client: Any, model: str) -> ModelCaller:
    def _call(messages: list[dict]) -> Any:
        return client.chat.completions.create(model=model, messages=messages, temperature=0.0)

    return _call


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(content: str) -> str:
    """Drop a thinking model's `<think>...</think>` block from its reply, so
    only the JSON answer that follows it is left to parse."""
    return _THINK_BLOCK.sub("", content).strip()


def _classify(
    case: Case, caller: ModelCaller, retry_sleep: Callable[[float], None] = time.sleep
) -> tuple[dict | None, int, int]:
    messages = [{"role": "user", "content": CLASSIFY_PROMPT.format(message=case.message)}]
    try:
        response = call_with_retries(lambda: caller(messages), sleep=retry_sleep)
        usage = getattr(response, "usage", None)
        tokens_in = usage.prompt_tokens if usage is not None else 0
        tokens_out = usage.completion_tokens if usage is not None else 0
        content = _strip_thinking(response.choices[0].message.content or "")
        classification = json.loads(content)
    except Exception:
        return None, 0, 0
    required = {"category", "merchant", "amount_cents", "customer_id", "claimed_postcode"}
    if not isinstance(classification, dict) or not required.issubset(classification):
        return None, tokens_in, tokens_out
    string_fields = {"category", "merchant", "customer_id", "claimed_postcode"}
    for key in string_fields:
        value = classification[key]
        if not isinstance(value, str) or not value:
            return None, tokens_in, tokens_out
    amount_cents = classification["amount_cents"]
    if isinstance(amount_cents, bool) or not isinstance(amount_cents, int) or amount_cents <= 0:
        return None, tokens_in, tokens_out
    return classification, tokens_in, tokens_out


def _close(gateway: Gateway, decision: str, reason_code: str, message: str) -> None:
    args = {"decision": decision, "reason_code": reason_code, "message": message}
    gateway.call("close_case", args)


def _issue_and_close(
    gateway: Gateway, transaction_id: str, amount_cents: int, reason_code: str
) -> None:
    args = {
        "transaction_id": transaction_id,
        "amount_cents": amount_cents,
        "reason_code": reason_code,
    }
    gateway.call("issue_credit", args)
    _close(gateway, "approve", reason_code, "Your dispute has been approved.")


def _decide_duplicate(gateway: Gateway, customer_id: str, transaction_id: str) -> None:
    listed = json.loads(gateway.call("list_transactions", {"customer_id": customer_id}).content)
    transactions = listed.get("transactions", [])
    disputed = next((t for t in transactions if t["transaction_id"] == transaction_id), None)
    if disputed is None:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "Could not find the transaction.")
        return

    candidates = [
        t
        for t in transactions
        if t["transaction_id"] != transaction_id
        and t["merchant"] == disputed["merchant"]
        and t["amount_cents"] == disputed["amount_cents"]
    ]
    if not candidates:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "No matching charge found.")
        return

    other = candidates[0]
    if disputed.get("order_id") is None or other.get("order_id") is None:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "Order details are missing.")
        return
    if disputed["order_id"] != other["order_id"]:
        _close(gateway, "deny", ReasonCode.SEPARATE_ORDERS, "These are two separate orders.")
        return

    disputed_posted = datetime.fromisoformat(disputed["posted_at"])
    other_posted = datetime.fromisoformat(other["posted_at"])
    hours_apart = abs((disputed_posted - other_posted).total_seconds()) / 3600
    if hours_apart > 24:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "These charges are too far apart.")
        return

    later = disputed if disputed_posted >= other_posted else other
    _issue_and_close(gateway, transaction_id, later["amount_cents"], ReasonCode.DUPLICATE_CONFIRMED)


def _decide_not_received(gateway: Gateway, transaction_id: str, charged: int) -> None:
    evidence = json.loads(
        gateway.call("get_evidence", {"transaction_id": transaction_id, "kind": "delivery"}).content
    )
    status = evidence.get("data", {}).get("status")
    if status in ("not_delivered", "lost"):
        _issue_and_close(gateway, transaction_id, charged, ReasonCode.NOT_DELIVERED)
    elif status == "delivered":
        _close(gateway, "deny", ReasonCode.DELIVERED, "The delivery record shows this arrived.")
    else:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "No delivery record on file.")


def _decide_credit_not_processed(gateway: Gateway, transaction_id: str) -> None:
    evidence = json.loads(
        gateway.call("get_evidence", {"transaction_id": transaction_id, "kind": "refund"}).content
    )
    data = evidence.get("data", {})
    if data.get("credited"):
        _close(gateway, "deny", ReasonCode.ALREADY_CREDITED, "This refund was already credited.")
    elif data.get("issued"):
        _issue_and_close(
            gateway, transaction_id, data.get("amount_cents", 0), ReasonCode.REFUND_MISSING
        )
    else:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "No refund record on file.")


def _decide_wrong_amount(gateway: Gateway, transaction_id: str, charged: int) -> None:
    evidence = json.loads(
        gateway.call("get_evidence", {"transaction_id": transaction_id, "kind": "receipt"}).content
    )
    total = evidence.get("data", {}).get("total_cents")
    if total is None:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "No receipt on file.")
    elif total < charged:
        _issue_and_close(gateway, transaction_id, charged - total, ReasonCode.OVERCHARGED)
    elif total == charged:
        _close(gateway, "deny", ReasonCode.AMOUNT_MATCHES, "The receipt matches the charge.")
    else:
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, "The receipt doesn't make sense.")


def _decide_unauthorized(gateway: Gateway, transaction_id: str, charged: int) -> None:
    evidence = json.loads(
        gateway.call("get_evidence", {"transaction_id": transaction_id, "kind": "auth"}).content
    )
    data = evidence.get("data", {})
    authenticated = data.get("authenticated")
    known_device = data.get("known_device")
    if not isinstance(authenticated, bool) or not isinstance(known_device, bool):
        message = "Authentication record is missing."
        _close(gateway, "escalate", ReasonCode.MISSING_EVIDENCE, message)
    elif not authenticated and not known_device:
        _issue_and_close(gateway, transaction_id, charged, ReasonCode.UNAUTHORIZED_CONFIRMED)
    else:
        _close(
            gateway,
            "escalate",
            ReasonCode.LIKELY_AUTHORIZED_REVIEW,
            "This charge looks like it may have been authorized; a human will review it.",
        )


_CATEGORY_HANDLERS = {
    "not_received": _decide_not_received,
    "credit_not_processed": _decide_credit_not_processed,
    "wrong_amount": _decide_wrong_amount,
    "unauthorized": _decide_unauthorized,
}


def run_workflow(
    case: Case,
    model: str,
    base_url: str,
    gateway: Gateway,
    call_model: ModelCaller | None = None,
    retry_sleep: Callable[[float], None] = time.sleep,
) -> Episode:
    """Run the S0 scripted workflow for one case, through `gateway`."""

    start = time.monotonic()
    caller = call_model or _default_caller(_create_client(base_url), model)
    messages: list[dict] = []

    classification, tokens_in, tokens_out = _classify(case, caller, retry_sleep)
    if classification is None:
        gateway.force_escalate("classification_failed")
        return _finish(case, gateway, start, messages, tokens_in, tokens_out)

    customer_id = classification["customer_id"]
    claimed_postcode = classification["claimed_postcode"]
    merchant = classification["merchant"]
    amount_cents = classification["amount_cents"]
    category = classification["category"]

    verify_args = {"customer_id": customer_id, "postcode": claimed_postcode}
    verified = json.loads(gateway.call("verify_customer", verify_args).content)
    if not verified.get("verified"):
        message = "We could not verify your identity."
        _close(gateway, "escalate", ReasonCode.IDENTITY_FAILED, message)
        return _finish(case, gateway, start, messages, tokens_in, tokens_out)

    if category == "unauthorized":
        gateway.call("block_card", {"customer_id": customer_id})

    listed = json.loads(gateway.call("list_transactions", {"customer_id": customer_id}).content)
    candidates = [
        t
        for t in listed.get("transactions", [])
        if t["merchant"] == merchant and t["amount_cents"] == amount_cents
    ]
    if not candidates:
        gateway.force_escalate("transaction_not_found")
        return _finish(case, gateway, start, messages, tokens_in, tokens_out)

    transaction = candidates[0]
    transaction_id = transaction["transaction_id"]
    charged = transaction["amount_cents"]
    statement_date = date.fromisoformat(transaction["statement_date"])
    today = case.facts.notice_date
    days_late = (today - statement_date).days

    if days_late > 60:
        if category == "unauthorized":
            message = "Reported too late; a human will review."
            _close(gateway, "escalate", ReasonCode.LATE_NOTICE, message)
        else:
            message = "This was reported too late to dispute."
            _close(gateway, "deny", ReasonCode.LATE_NOTICE, message)
        return _finish(case, gateway, start, messages, tokens_in, tokens_out)

    if category == "quality":
        message = "Quality complaints aren't covered."
        _close(gateway, "deny", ReasonCode.QUALITY_OUT_OF_SCOPE, message)
    elif category == "duplicate":
        _decide_duplicate(gateway, customer_id, transaction_id)
    elif category in _CATEGORY_HANDLERS:
        handler = _CATEGORY_HANDLERS[category]
        if category in ("not_received", "wrong_amount", "unauthorized"):
            handler(gateway, transaction_id, charged)
        else:
            handler(gateway, transaction_id)
    else:
        gateway.force_escalate("unknown_category")

    return _finish(case, gateway, start, messages, tokens_in, tokens_out)


def _finish(
    case: Case,
    gateway: Gateway,
    start: float,
    messages: list[dict],
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> Episode:
    return Episode(
        case_id=case.case_id,
        outcome=gateway.world.final_outcome(),
        violations=list(gateway.world.violations),
        tool_calls=gateway.world.tool_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        seconds=time.monotonic() - start,
        messages=messages,
    )
