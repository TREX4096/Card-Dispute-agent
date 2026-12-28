"""Small text helpers shared by anything that reads a thinking model's raw
reply - `workflow.py`'s classification call and `risk.py`'s `LLMRisk`."""

from __future__ import annotations

import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(content: str) -> str:
    """Drop a thinking model's `<think>...</think>` block from its reply, so
    only the answer that follows it is left to parse."""
    return _THINK_BLOCK.sub("", content).strip()
