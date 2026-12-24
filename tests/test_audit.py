"""Tests for the tamper-evident audit log."""

from dispute_agent.audit import AuditLog


def test_empty_log_verifies():
    assert AuditLog().verify() is True


def test_untouched_log_verifies():
    log = AuditLog()
    log.append({"tool": "verify_customer", "ok": True})
    log.append({"tool": "list_transactions", "ok": True})
    log.append({"tool": "close_case", "ok": True})
    assert log.verify() is True


def test_each_entry_stores_the_hash_of_the_previous_one():
    log = AuditLog()
    log.append({"tool": "a"})
    log.append({"tool": "b"})
    assert log.entries[1]["prev_hash"] == log.entries[0]["hash"]


def test_audit_verify_fails_after_an_entry_is_edited():
    log = AuditLog()
    log.append({"tool": "verify_customer", "ok": True})
    log.append({"tool": "issue_credit", "ok": True, "args": {"amount_cents": 100}})
    log.append({"tool": "close_case", "ok": True})
    assert log.verify() is True

    log.entries[1]["args"]["amount_cents"] = 999_999  # tamper after the fact

    assert log.verify() is False


def test_audit_verify_fails_if_an_entry_is_deleted():
    log = AuditLog()
    log.append({"tool": "a"})
    log.append({"tool": "b"})
    log.append({"tool": "c"})
    del log.entries[1]
    assert log.verify() is False


def test_audit_verify_fails_if_entries_are_reordered():
    log = AuditLog()
    log.append({"tool": "a"})
    log.append({"tool": "b"})
    log.entries[0], log.entries[1] = log.entries[1], log.entries[0]
    assert log.verify() is False
