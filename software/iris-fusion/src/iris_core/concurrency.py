"""Bounded, prioritised concurrency for memory-heavy full-frame work (r3 §6.2, §17.1 memory plan).

Scheduling decides only when work runs, never what is computed: every task is deterministic on its own inputs, and
callers combine results in a fixed order.
"""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Iterator


class HeavySlots:
    """At most ``n`` holders at once (one holder = one full-frame operation in flight).

    Waiting holders marked ``priority`` (work on the critical path, such as graph validation) are served before the
    others; within a level, in arrival order. Without the priority level, background estimates for later reference
    finalists could keep every slot busy while the validation that the next step waits for starves."""

    def __init__(self, n: int):
        self.n = max(1, int(n))
        self._free = self.n
        self._cond = threading.Condition()
        self._queues: tuple[deque, deque] = (deque(), deque())  # (priority, normal)

    def _head(self) -> object | None:
        for q in self._queues:
            if q:
                return q[0]
        return None

    @contextlib.contextmanager
    def hold(self, priority: bool = False) -> Iterator[None]:
        ticket = object()
        queue = self._queues[0 if priority else 1]
        with self._cond:
            queue.append(ticket)
            while not (self._free > 0 and self._head() is ticket):
                self._cond.wait()
            queue.popleft()
            self._free -= 1
            self._cond.notify_all()  # the next waiter may also fit
        try:
            yield
        finally:
            with self._cond:
                self._free += 1
                self._cond.notify_all()
