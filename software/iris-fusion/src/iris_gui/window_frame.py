"""Per-window Windows caption colors; never change system appearance settings."""

from __future__ import annotations

import ctypes
import sys


def _colorref(color: str | None) -> int:
    if color is None:
        return 0xFFFFFFFF  # DWMWA_COLOR_DEFAULT restores the system's colors.
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return red | (green << 8) | (blue << 16)


def apply_titlebar(handle: int, *, dark: bool, background: str | None, foreground: str | None) -> bool:
    """Use documented DWM attributes when supported; leave older systems functional."""
    if sys.platform != "win32" or not handle:
        return False
    try:
        setter = ctypes.WinDLL("dwmapi", use_last_error=True).DwmSetWindowAttribute
        setter.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)
        setter.restype = ctypes.c_long
        results = []
        for attribute, value in ((20, int(dark)), (35, _colorref(background)), (36, _colorref(foreground))):
            native_value = ctypes.c_uint32(value)
            results.append(setter(handle, attribute, ctypes.byref(native_value), ctypes.sizeof(native_value)))
        return all(result >= 0 for result in results)
    except (AttributeError, OSError):
        return False
