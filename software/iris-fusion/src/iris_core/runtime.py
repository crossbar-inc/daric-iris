"""Process-wide numerical settings of the deterministic engine (r3 §16: OpenCL/GPU paths off, bounded numerical
threading; libraries, build metadata and CPU-dispatch settings recorded with every run).

Analysis results do not depend on the OpenCV thread count (every OpenCV operation the engine uses was checked to be
bitwise identical at 1, 3 and 8 threads and at every input buffer alignment, except ``cv2.magnitude``, which the
engine therefore does not use). The bound keeps resource use predictable; it is not a correctness switch.
"""

from __future__ import annotations

import os
import platform
import sys
import threading

import cv2
import numpy as np

OPENCV_THREADS_MAX = 8
FILE_THREADS_MAX = 8  # threads for independent per-file work, e.g. PNG encoding (IRIS-037 P1.6); results never depend on it
MEMORY_CAP_MAX = 4 * 2**30   # r3 §6.2 default engine working-memory cap: min(4 GiB, 35 % of available RAM)
MEMORY_CAP_FRACTION = 0.35
_CONFIGURE_LOCK = threading.Lock()


def available_memory_bytes() -> int | None:
    """Physical memory currently available to new allocations, or None if the platform does not say."""
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        return int(st.ullAvailPhys) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def memory_cap() -> int:
    """The engine's working-memory budget for this run: min(4 GiB, 35 % of currently available RAM) (r3 §6.2)."""
    avail = available_memory_bytes()
    return MEMORY_CAP_MAX if avail is None else int(min(MEMORY_CAP_MAX, MEMORY_CAP_FRACTION * avail))


def file_threads(n_items: int) -> int:
    """Threads for ``n_items`` independent per-file tasks (encoding, decoding, hashing), bounded like OpenCV's."""
    return max(1, min(FILE_THREADS_MAX, os.cpu_count() or 1, n_items))


def configure() -> None:
    """Apply the engine's settings to this process (idempotent): OpenCL off, OpenCV threads bounded."""
    cv2.ocl.setUseOpenCL(False)
    desired = max(1, min(OPENCV_THREADS_MAX, os.cpu_count() or 1))
    # setNumThreads is not thread-safe, including redundant calls while another
    # view is computing. Creators configure before spawning work; later callers
    # only inspect the already configured pool. Serialize initial callers too.
    with _CONFIGURE_LOCK:
        if cv2.getNumThreads() != desired:
            cv2.setNumThreads(desired)


def _build_line(info: str, label: str) -> str | None:
    for line in info.splitlines():
        if line.strip().startswith(label):
            return " ".join(line.split(":", 1)[1].split()) or None
    return None


def describe() -> dict:
    """What produced the numbers: library versions, OpenCV CPU baseline/dispatch and threading, platform."""
    info = cv2.getBuildInformation()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_cpu_baseline": _build_line(info, "Baseline"),
        "opencv_cpu_dispatch": _build_line(info, "Dispatched code generation"),
        "opencv_threads": int(cv2.getNumThreads()),
        "opencv_opencl_in_use": bool(cv2.ocl.useOpenCL()),
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }
