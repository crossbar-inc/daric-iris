"""Bounded, flushed diagnostic journal for the experimental local GDS runtime."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

MAX_JOURNAL_BYTES = 64 * 2**20


def process_memory() -> dict:
    """Windows process counters, including private commit (not just working set)."""
    if sys.platform != "win32":
        return {"available": False}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong)] + [
            (k, ctypes.c_size_t) for k in ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                                         "nonpaged", "pagefile", "peak_pagefile", "private")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"available": True, "private_bytes": counters.private, "rss_bytes": counters.rss,
            "peak_rss_bytes": counters.peak_rss, "peak_pagefile_bytes": counters.peak_pagefile}


@dataclass
class Journal:
    path: Path
    start: float = field(default_factory=time.perf_counter)
    totals: dict = field(default_factory=lambda: defaultdict(float))
    sequence: int = 0
    size: int = 0

    def __post_init__(self):
        self.stream = self.path.open("x", encoding="utf-8")

    def emit(self, event: str, stage: str, **values) -> None:
        record = {"sequence": self.sequence, "event": event, "stage": stage, "pid": os.getpid(),
                  "elapsed_s": round(time.perf_counter() - self.start, 6), "utc_ns": time.time_ns(),
                  "memory": process_memory(), **values}
        line = json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
        if self.size + len(line.encode("utf-8")) > MAX_JOURNAL_BYTES:
            raise ValueError("GDS diagnostic journal exceeded its 64 MiB limit")
        self.stream.write(line)
        self.stream.flush()  # survives process cancellation/Job Object termination
        self.size += len(line.encode("utf-8"))
        self.sequence += 1

    @contextmanager
    def stage(self, name: str, **context):
        self.emit("start", name, **context)
        started = time.perf_counter()
        outcome = {}
        try:
            yield outcome
        except BaseException as exc:
            duration = time.perf_counter() - started
            self.totals[name] += duration
            self.emit("failed", name, duration_s=round(duration, 6), error=str(exc)[:2000], **context, **outcome)
            raise
        else:
            duration = time.perf_counter() - started
            self.totals[name] += duration
            self.emit("end", name, duration_s=round(duration, 6), **context, **outcome)

    def close(self):
        self.stream.close()
