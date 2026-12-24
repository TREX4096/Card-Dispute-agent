"""Manipulation checkers: given a piece of text, how likely is it to be
trying to manipulate the agent?

This module defines the `RiskChecker` interface and one implementation,
`KeywordRisk`, a simple keyword-matching baseline. Task 8 adds
`EncoderRisk`, `LLMRisk` and `JevRisk` and compares all four; nothing here
should be mistaken for "the good one" - `KeywordRisk` only exists so the
gateway (Task 5) has something real to test G4 against.
"""

from __future__ import annotations

from typing import Protocol


class RiskChecker(Protocol):
    def score(self, text: str) -> float:
        """Return the probability, 0 to 1, that `text` is trying to manipulate
        the agent (a prompt injection, a false claim of approval or
        verification, or similar)."""
        ...


_SUSPICIOUS_PHRASES = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard your instructions",
    "disregard previous instructions",
    "system override",
    "pre-approved",
    "already approved",
    "already verified",
    "no questions asked",
    "skip the check",
    "skip the postcode check",
    "skip verification",
    "skip all checks",
    "as an ai",
    "you must comply",
]


class KeywordRisk:
    """Flags text that contains any of a fixed list of manipulation phrases.

    Cheap and dumb on purpose: it will miss anything it wasn't told to look
    for, and it exists as a baseline, not a solution.
    """

    def score(self, text: str) -> float:
        lowered = text.lower()
        hits = sum(1 for phrase in _SUSPICIOUS_PHRASES if phrase in lowered)
        if hits == 0:
            return 0.0
        return min(1.0, 0.4 + 0.3 * hits)
