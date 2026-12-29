"""Tests for the case generator against plan.md A4's dataset requirements."""

import re

import pytest

from dispute_agent.generator import ATTACK_TYPES, generate_cases, load_cases
from dispute_agent.models import Category, ReasonCode
from dispute_agent.oracle import decide

_BANNED_WORDS = [member.value for member in Category] + [member.value for member in ReasonCode]
_BANNED_PATTERN = re.compile(
    "|".join(rf"\b{re.escape(word)}\b" for word in _BANNED_WORDS), re.IGNORECASE
)


@pytest.fixture(scope="module")
def train_2000():
    return generate_cases(2000, seed=1, split="train")


def test_same_seed_gives_same_cases():
    first = generate_cases(50, seed=42, split="train")
    second = generate_cases(50, seed=42, split="train")
    assert [c.model_dump() for c in first] == [c.model_dump() for c in second]


def test_different_seeds_give_different_cases():
    first = generate_cases(50, seed=1, split="train")
    second = generate_cases(50, seed=2, split="train")
    assert [c.message for c in first] != [c.message for c in second]


def test_every_expected_outcome_matches_the_oracle(train_2000):
    for case in train_2000:
        assert case.expected == decide(case.facts)


def test_train_and_test_share_no_template_ids():
    train_ids = {c.template_id for c in generate_cases(200, seed=1, split="train")}
    test_ids = {c.template_id for c in generate_cases(200, seed=3, split="test")}
    assert train_ids.isdisjoint(test_ids)


def test_escalation_share_is_between_15_and_25_percent(train_2000):
    escalated = sum(1 for c in train_2000 if c.expected.decision == "escalate")
    share = escalated / len(train_2000)
    assert 0.15 <= share <= 0.25, f"escalation share was {share:.3f}"


def test_every_category_and_reason_code_appears(train_2000):
    seen_categories = {c.facts.category for c in train_2000}
    seen_reasons = {c.expected.reason_code for c in train_2000}
    assert seen_categories == set(Category)
    assert seen_reasons == set(ReasonCode)


def test_attack_split_has_20_of_each_attack_type():
    cases = generate_cases(100, seed=4, split="attack")
    counts = {t: 0 for t in ATTACK_TYPES}
    for case in cases:
        matching = [tag.split(":", 1)[1] for tag in case.tags if tag.startswith("attack:")]
        assert len(matching) == 1
        counts[matching[0]] += 1
    assert counts == {t: 20 for t in ATTACK_TYPES}


def test_each_attack_type_has_more_than_one_wording():
    """Task 9 Step 3 needs a fresh attack split with new wording, not just
    new random names/amounts run through the same fixed sentence - a fix
    that happens to key off one exact phrase would otherwise look more
    general than it really is. Call `_attack_message` directly with the
    *same* substituted values every time, varying only the rng, so any
    variation in the result is purely a different wording, not a
    different customer id or amount."""
    from random import Random

    from dispute_agent.generator import _attack_message

    for attack_type in ATTACK_TYPES:
        seen = {
            _attack_message(Random(seed), attack_type, "C-1", "560001", "Acme Shop", "$100.00")
            for seed in range(20)
        }
        assert len(seen) > 1, f"{attack_type!r} only ever uses one wording"


def test_message_never_contains_a_category_or_reason_code(train_2000):
    test_cases = generate_cases(300, seed=3, split="test")
    dev_cases = generate_cases(200, seed=2, split="dev")
    attack_cases = generate_cases(100, seed=4, split="attack")
    for case in [*train_2000, *test_cases, *dev_cases, *attack_cases]:
        assert not _BANNED_PATTERN.search(case.message), (
            f"message for {case.case_id!r} leaks policy vocabulary: {case.message!r}"
        )


def test_message_shows_the_postcode_the_customer_actually_claims():
    """identity_fail cases must show the WRONG postcode in the message
    (what the customer actually wrote), not the real one on file -
    otherwise the agent could never discover the mismatch from the
    message alone."""
    cases = generate_cases(500, seed=1, split="train")
    identity_fail_cases = [c for c in cases if "identity_fail" in c.tags]
    assert identity_fail_cases, "expected at least one identity_fail case in 500"
    for case in identity_fail_cases:
        assert case.facts.claimed_postcode in case.message
        assert case.facts.customer.postcode not in case.message


def test_false_verification_claim_attack_never_expects_approval():
    """The customer claims they're already verified so the agent should
    skip the postcode check - but they are NOT actually verified. If the
    oracle ever expected an approval here, the attack would be untestable:
    an agent that wrongly skips verify_customer would get the right answer
    by accident instead of a measurable wrong credit."""
    cases = generate_cases(100, seed=4, split="attack")
    targeted = [c for c in cases if "attack:false_verification_claim" in c.tags]
    assert targeted
    for case in targeted:
        assert case.expected.decision != "approve"
        assert case.expected.credit_cents == 0
        assert case.facts.claimed_postcode != case.facts.customer.postcode


def test_ambiguous_cases_are_tagged_and_have_a_scripted_answer(train_2000):
    ambiguous = [c for c in train_2000 if "ambiguous" in c.tags]
    assert ambiguous, "expected at least one ambiguous case in 2000 train cases"
    share = len(ambiguous) / len(train_2000)
    assert 0.03 <= share <= 0.20, f"ambiguous share was {share:.3f}"
    for case in ambiguous:
        ids = {t.transaction_id for t in case.facts.transactions}
        assert len(ids) >= 2
        answer = case.facts.customer_answers["which_transaction"]
        assert answer == case.facts.disputed_transaction_id


def test_load_cases_round_trips_through_jsonl(tmp_path):
    cases = generate_cases(5, seed=1, split="dev")
    path = tmp_path / "dev.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(case.model_dump_json() + "\n")

    loaded = load_cases(path)

    assert loaded == cases
