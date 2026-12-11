"""Dedicated installed converter: same bounded handshake and renderer as source builds."""

import ctypes
import sys

from iris_core.layout_backend import main

if __name__ == "__main__":
    # Prevent upgrades while the standalone worker is active, including GUI shutdown.
    ctypes.windll.kernel32.CreateMutexW.restype = ctypes.c_void_p
    ctypes.windll.kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "IRISFusion.WorkerMutex")
    if not mutex:
        raise ctypes.WinError()
    sys.exit(main())
