"""Retry a model call a few times before giving up.

Both S0 (`workflow.py`) and S1+ (`agent.py`) call the model over an SSH
tunnel that occasionally drops for a few seconds. When it does, the model
call raises - the exact same way a genuinely crashed model server would -
so without a retry here, a dropped tunnel gets scored as a model failure
it never was.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def call_with_retries(
    call: Callable[[], T],
    *,
    attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call `call()`, retrying with a short backoff on any exception, up to
    `attempts` tries total. Re-raises the last exception if every attempt
    fails."""
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                sleep(2**attempt)
    assert last_exc is not None
    raise last_exc
