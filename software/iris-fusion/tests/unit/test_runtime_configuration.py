"""OpenCV's process-wide thread setter must not run inside concurrent work."""
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2

from iris_core import runtime


def test_configure_initializes_once_and_does_not_reset_an_active_pool(monkeypatch):
    before = cv2.getNumThreads()
    original = cv2.setNumThreads
    calls = []
    monkeypatch.setattr(runtime, "OPENCV_THREADS_MAX", 2)
    monkeypatch.setattr(runtime.os, "cpu_count", lambda: 8)

    def set_threads(n):
        assert threading.current_thread() is threading.main_thread()
        calls.append(n)
        original(n)

    try:
        original(1)
        monkeypatch.setattr(cv2, "setNumThreads", set_threads)
        runtime.configure()
        def configure(_):
            runtime.configure()
            return cv2.getNumThreads(), cv2.ocl.useOpenCL()
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(configure, range(16))) == [(2, False)] * 16
        assert calls == [2]
    finally:
        original(before)
