"""Runtime self-audit used by packaged self-tests (r3 §18.6, T35a).

Lists the DLLs/modules mapped into the current process so a packaged run can prove that no Python, Qt or FFmpeg
library was picked up from outside the installation folder.
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes


def loaded_module_paths() -> list[str]:
    if sys.platform != "win32":
        return []
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD,
                                         ctypes.POINTER(wintypes.DWORD)]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    proc = kernel32.GetCurrentProcess()
    count = 1024
    while True:
        mods = (wintypes.HMODULE * count)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModules(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed)):
            raise OSError(ctypes.get_last_error(), "EnumProcessModules failed")
        n = needed.value // ctypes.sizeof(wintypes.HMODULE)
        if n <= count:
            break
        count = n
    kernel32.GetLongPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    out = []
    buf = ctypes.create_unicode_buffer(32768)
    long_buf = ctypes.create_unicode_buffer(32768)
    for i in range(n):
        if psapi.GetModuleFileNameExW(proc, mods[i], buf, len(buf)):
            path = buf.value
            # Expand 8.3 short names (e.g. LONGNA~1.EXT) so paths compare reliably with the installation folder.
            if kernel32.GetLongPathNameW(path, long_buf, len(long_buf)):
                path = long_buf.value
            out.append(os.path.normcase(os.path.abspath(path)))
    return sorted(set(out))


def foreign_modules(install_dir: str, modules: list[str] | None = None) -> list[str]:
    """Modules that are neither inside the installation folder nor part of Windows itself."""
    windir = os.path.normcase(os.path.abspath(os.environ.get("WINDIR", r"C:\Windows")))
    root = os.path.normcase(os.path.abspath(install_dir))
    mods = loaded_module_paths() if modules is None else modules
    return [m for m in mods if not (m.startswith(root + os.sep) or m.startswith(windir + os.sep))]
