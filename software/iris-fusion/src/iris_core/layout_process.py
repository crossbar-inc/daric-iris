"""One Windows-bounded subprocess for experimental design-reference jobs."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from . import runtime

RENDER_TIMEOUT_S = 900


def backend_command(request_path: Path) -> list[str]:
    """Frozen apps use their sibling converter, never a system Python or the GUI."""
    if getattr(sys, "frozen", False):
        return [str(Path(sys.executable).with_name("iris-gds.exe")), str(request_path)]
    return [sys.executable, "-m", "iris_core.layout_backend", str(request_path)]


@dataclass(frozen=True)
class OfflineBudget:
    """Separate finite preparation envelope; never changes ordinary regional deadlines."""

    seconds: float = 43200
    stall_seconds: float = 900
    disk_bytes: int = 2 * 2**30
    backend_cap_bytes: int = 2462714675

    def validate(self) -> None:
        from .layout_alignment import _number

        _number(self.seconds, .01, 43200, "offline deadline")
        _number(self.stall_seconds, .01, 900, "offline stall deadline")
        if type(self.disk_bytes) is not int or not 1024 <= self.disk_bytes <= 2 * 2**30:
            raise ValueError("invalid offline disk budget")
        if type(self.backend_cap_bytes) is not int or not 512 * 2**20 <= self.backend_cap_bytes <= 2462714675:
            raise ValueError("invalid offline memory budget")


class _Basic(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong), ("flags", wintypes.DWORD),
                ("min_working", ctypes.c_size_t), ("max_working", ctypes.c_size_t), ("active", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]


class _IO(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in ("read", "write", "other", "read_bytes", "write_bytes", "other_bytes")]


class _Extended(ctypes.Structure):
    _fields_ = [("basic", _Basic), ("io", _IO), ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class MemoryJob:
    """Bounds the actual backend and its descendants; no unbounded fallback."""

    def __init__(self, pid: int | None, cap: int):
        if sys.platform != "win32":
            raise ValueError("The bounded experimental GDS runtime is currently qualified for Windows only")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        k = self.kernel
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = k.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _Extended()
        limits.basic.flags = 0x100 | 0x200 | 0x2000  # process/job committed memory; kill descendants on close
        limits.process_memory = limits.job_memory = cap
        try:
            if not k.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if pid is not None:
                self.include(pid)
        except BaseException:
            self.close()
            raise

    def include(self, pid: int) -> None:
        """Also attach children born before launcher assignment, with explicit membership attestation."""
        k = self.kernel
        process = k.OpenProcess(0x1000 | 0x100 | 0x1, False, pid)  # query-limited, set-quota, terminate
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            inside = wintypes.BOOL()
            if not k.IsProcessInJob(process, self.handle, ctypes.byref(inside)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not inside.value and not k.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
            if not k.IsProcessInJob(process, self.handle, ctypes.byref(inside)) or not inside.value:
                raise ValueError("backend process is not in its bounded Windows job")
        finally:
            k.CloseHandle(process)

    def peak(self) -> int:
        limits = _Extended()
        if not self.kernel.QueryInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(limits.peak_job)

    def close(self) -> None:
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def run_backend(request: dict, work: Path, *, cancel_check=None, progress=None, offline_budget: OfflineBudget | None = None) -> dict:
    """Backend writes only into this job's fresh partial directory; caller publishes it."""
    check = cancel_check or (lambda: None)
    say = progress or (lambda *_: None)
    offline = request.get("operation") == "prepare_offline"
    if offline != (offline_budget is not None):
        raise ValueError("offline preparation requires its explicit separate budget")
    if offline_budget:
        offline_budget.validate()
    if not work.is_dir() or any(work.iterdir()):
        raise ValueError("backend requires a fresh empty work directory; existing evidence is preserved")
    total_cap = runtime.memory_cap()
    cap = total_cap - 384 * 2**20  # reserve the Python supervisor and small venv redirector
    if offline_budget:
        cap = min(cap, offline_budget.backend_cap_bytes)
        total_cap = cap + 384 * 2**20
    if cap < 512 * 2**20:
        (work / "supervisor-result.json").write_text(json.dumps({
            "status": "failed", "error": "insufficient available memory for the bounded GDS backend",
            "total_working_cap_bytes": total_cap, "backend_job_cap_bytes": cap,
            "backend_job_membership_verified": False}), encoding="utf-8")
        raise ValueError("insufficient available memory for the bounded GDS backend")
    request_path = work / "backend-request.json"
    request_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
    stderr_path = work / "backend-stderr.txt"
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if getattr(sys, "frozen", False):
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    events: list[dict] = []
    lock = threading.Lock()
    stream_errors = []
    start = time.monotonic()
    peak = 0
    ready = False
    timeout = RENDER_TIMEOUT_S if request["operation"] in ("render", "qualify_regions", "profile_regions", "compare_preflight") else 600
    if offline_budget:
        timeout = offline_budget.seconds
    status, error, last_progress = "failed", None, None
    next_sample = 0.0
    last_event_time = start
    next_disk_check = 0.0
    disk_peak = 0
    memory_log = (work / "supervisor-memory.jsonl").open("x", encoding="utf-8")
    with stderr_path.open("w", encoding="utf-8") as stderr:
        try:
            process = subprocess.Popen(backend_command(request_path),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env, text=True,
                                       encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except OSError as exc:
            memory_log.close()
            (work / "supervisor-result.json").write_text(json.dumps({
                "status": "failed", "error": f"backend startup: {exc}", "total_working_cap_bytes": total_cap,
                "backend_job_cap_bytes": cap, "backend_job_membership_verified": False,
                "elapsed_s": round(time.monotonic() - start, 6)}), encoding="utf-8")
            raise
        job = None
        reader = None
        try:
            # A late-born venv child can already belong to its redirector's own job. Assigning the
            # redirector first creates incompatible sibling jobs. Start empty and attach the actual
            # interpreter after its handshake; the redirector stays in the supervisor reserve.
            job = MemoryJob(None, cap)

            def receive():
                try:
                    while line := process.stdout.readline(4097):
                        if len(line) > 4096:
                            raise ValueError("oversized backend progress event")
                        try:
                            event = json.loads(line)
                        except ValueError as exc:
                            raise ValueError(f"non-JSON backend output: {line[:240]!r}") from exc
                        if not isinstance(event, dict):
                            raise ValueError("backend event must be an object")
                        if set(event) == {"ready_pid"}:
                            if type(event["ready_pid"]) is not int or not 0 < event["ready_pid"] < 2**32:
                                raise ValueError("invalid backend process identity")
                        elif (set(event) != {"stage", "done", "total"} or
                              not isinstance(event["stage"], str) or len(event["stage"]) > 160 or
                              type(event["done"]) is not int or type(event["total"]) is not int or
                              not 0 <= event["done"] <= event["total"]):
                            raise ValueError("invalid backend progress event")
                        with lock:
                            if len(events) >= 1024:
                                raise ValueError("backend event limit exceeded")
                            events.append(event)
                except (ValueError, OSError) as exc:
                    stream_errors.append(str(exc))

            reader = threading.Thread(target=receive, daemon=True)
            reader.start()
            while process.poll() is None:
                peak = max(peak, job.peak())
                elapsed = time.monotonic() - start
                if elapsed >= next_sample:
                    memory_log.write(json.dumps({"elapsed_s": round(elapsed, 6), "peak_job_private_bytes": peak,
                                                 "membership_verified": ready, "last_progress": last_progress}) + "\n")
                    memory_log.flush()
                    next_sample = elapsed + .5
                if peak > cap * .94:
                    raise ValueError("GDS backend exceeded the proactive memory guard; no reference published")
                if time.monotonic() - start > timeout:
                    raise ValueError(f"GDS backend exceeded the {timeout}s limit; no reference published")
                if offline_budget:
                    if time.monotonic() - last_event_time > offline_budget.stall_seconds:
                        raise ValueError("offline preparation exceeded its progress/stall limit")
                    if elapsed >= next_disk_check:
                        used = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
                        disk_peak = max(disk_peak, used)
                        if used > offline_budget.disk_bytes * .94 or shutil.disk_usage(work).free < 128 * 2**20:
                            raise ValueError("offline preparation exceeded its disk guard")
                        next_disk_check = elapsed + 15
                if not ready and time.monotonic() - start > 30:
                    raise ValueError("GDS backend did not announce its interpreter within 30 seconds")
                if stderr_path.stat().st_size > 4 * 2**20:
                    raise ValueError("GDS backend stderr exceeded its 4 MiB limit")
                if stream_errors:
                    raise ValueError("GDS backend protocol failure: " + "; ".join(stream_errors))
                with lock:
                    pending = events[:]
                    events.clear()
                for event in pending:
                    last_event_time = time.monotonic()
                    if "ready_pid" in event:
                        if ready:
                            raise ValueError("backend announced more than one interpreter")
                        job.include(event["ready_pid"])
                        ready = True
                        process.stdin.write("GO\n")
                        process.stdin.flush()
                        process.stdin.close()
                    elif ready:
                        last_progress = event
                        say(event["stage"], event["done"], event["total"])
                    else:
                        raise ValueError("backend progressed before its memory job was verified")
                check()
                time.sleep(.05)
            peak = max(peak, job.peak())
            if reader:
                reader.join(timeout=2)
            if process.returncode or stream_errors or not ready:
                raise ValueError(f"GDS backend failed ({process.returncode}): {stderr_path.read_text(encoding='utf-8')[-3000:]}")
            diagnostics = stderr_path.read_text(encoding="utf-8").strip()
            if diagnostics:
                raise ValueError("GDS backend emitted diagnostics; completeness refused: " + diagnostics[-3000:])
            check()
            result = json.loads((work / "backend-result.json").read_text(encoding="utf-8"))
            if offline_budget:
                disk_peak = max(disk_peak, sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))
                if disk_peak > offline_budget.disk_bytes:
                    raise ValueError("offline preparation final disk budget exceeded")
            status = "complete"
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if job:
                peak = max(peak, job.peak())
                job.close()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            if reader:
                reader.join(timeout=2)
            if not process.stdin.closed:
                process.stdin.close()
            process.stdout.close()
            memory_log.close()
            resources = {"status": status, "error": error, "last_progress": last_progress,
                         "protocol_errors": stream_errors,
                         "total_working_cap_bytes": total_cap, "backend_job_cap_bytes": cap,
                         "peak_backend_job_private_bytes": peak, "proactive_fraction": .94, "deadline_s": timeout,
                         "elapsed_s": round(time.monotonic() - start, 6),
                         "memory_enforcement": "Windows job, actual backend and descendants, process and aggregate",
                         "sample_interval_ms": 50, "persisted_sample_interval_ms": 500,
                         "backend_threads": 1, "opencl": False, "backend_job_membership_verified": ready}
            if offline_budget:
                resources.update(stall_seconds=offline_budget.stall_seconds, disk_limit_bytes=offline_budget.disk_bytes,
                                 peak_observed_disk_bytes=disk_peak)
            (work / "supervisor-result.json").write_text(json.dumps(resources, allow_nan=False), encoding="utf-8")
    return {"result": result, "resources": resources}
