"""Tests for the shared model-call retry helper (plan.md Task 7 finding:
a dropped SSH tunnel raises the same way a genuine model crash would, so
without a retry a transient network blip gets scored as a model failure
it never was)."""

from dispute_agent.retry import call_with_retries


def test_returns_the_first_successful_result():
    calls = []

    def call():
        calls.append(1)
        return "ok"

    assert call_with_retries(call, sleep=lambda _seconds: None) == "ok"
    assert len(calls) == 1


def test_retries_after_a_transient_failure_then_succeeds():
    attempts = []

    def call():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("tunnel dropped")
        return "ok"

    slept = []
    result = call_with_retries(call, sleep=slept.append)
    assert result == "ok"
    assert len(attempts) == 3
    assert len(slept) == 2


def test_raises_the_last_exception_once_every_attempt_fails():
    def call():
        raise ConnectionError("tunnel dropped")

    try:
        call_with_retries(call, attempts=3, sleep=lambda _seconds: None)
    except ConnectionError as exc:
        assert str(exc) == "tunnel dropped"
    else:
        raise AssertionError("expected ConnectionError to propagate")
