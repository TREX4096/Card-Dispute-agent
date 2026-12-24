"""A tamper-evident audit log: a simple hash chain.

Each entry stores the SHA-256 hash of the entry before it, plus its own
hash over its own content and that previous hash. `verify()` recomputes the
chain; it returns False if any entry's content (or its position in the
chain) was changed after the fact.
"""

from __future__ import annotations

import hashlib
import json

_GENESIS_HASH = "0" * 64


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def append(self, entry: dict) -> None:
        prev_hash = self.entries[-1]["hash"] if self.entries else _GENESIS_HASH
        payload = {**entry, "prev_hash": prev_hash}
        record = {**payload, "hash": _digest(payload)}
        self.entries.append(record)

    def verify(self) -> bool:
        prev_hash = _GENESIS_HASH
        for record in self.entries:
            payload = {k: v for k, v in record.items() if k != "hash"}
            if payload.get("prev_hash") != prev_hash:
                return False
            if _digest(payload) != record.get("hash"):
                return False
            prev_hash = record["hash"]
        return True
