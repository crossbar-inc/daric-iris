"""Native caption requests are scoped to owned windows and reversible with the theme."""

import ctypes
from types import SimpleNamespace

import pytest

from iris_gui import window_frame


@pytest.mark.parametrize("dark,background,foreground,expected", [
    (True, "#171b20", "#e8edf2", [1, 0x201B17, 0xF2EDE8]),
    (False, "#f3f5f7", "#17212b", [0, 0xF7F5F3, 0x2B2117]),
    (False, None, None, [0, 0xFFFFFFFF, 0xFFFFFFFF]),
])
def test_caption_attributes_preserve_native_handle_and_restore_system_colors(monkeypatch, dark, background, foreground, expected):
    calls = []
    def setter(handle, attribute, value, size):
        calls.append((handle, attribute, ctypes.cast(value, ctypes.POINTER(ctypes.c_uint32)).contents.value, size))
        return 0
    monkeypatch.setattr(window_frame.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(DwmSetWindowAttribute=setter), raising=False)
    handle = 0x123456789
    assert window_frame.apply_titlebar(handle, dark=dark, background=background, foreground=foreground)
    assert calls == [(handle, attr, value, 4) for attr, value in zip((20, 35, 36), expected, strict=True)]
    assert setter.argtypes[0] is ctypes.c_void_p


def test_unsupported_native_caption_attributes_do_not_break_the_app(monkeypatch):
    def unsupported(*args):
        return -2147024809  # E_INVALIDARG on a Windows version without these attributes.
    monkeypatch.setattr(window_frame.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(DwmSetWindowAttribute=unsupported), raising=False)
    assert not window_frame.apply_titlebar(1234, dark=True, background="#171b20", foreground="#e8edf2")
    assert not window_frame.apply_titlebar(0, dark=True, background="#171b20", foreground="#e8edf2")


def test_live_frame_updates_are_scoped_to_owned_windows_and_reset_for_high_contrast(monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QDialog, QWidget

    from iris_gui import theme as themes

    app = QApplication.instance() or QApplication([])
    root, unrelated = QWidget(), QDialog()
    themes.role(root, "window")
    dialog = QDialog(root)
    for widget in (root, dialog, unrelated):
        widget.show()
    app.processEvents()
    calls = []
    monkeypatch.setattr(app, "platformName", lambda: "windows")
    # Earlier GUI tests can retain app-owned windows; isolate this test's window inventory.
    monkeypatch.setattr(app, "topLevelWidgets", lambda: [root, dialog, unrelated])
    monkeypatch.setattr(themes, "apply_titlebar", lambda handle, **colors: calls.append((handle, colors)) or True)
    theme = themes.ensure_theme()
    try:
        for mode in ("dark", "light", "high-contrast", "dark"):
            monkeypatch.setattr(theme, "appearance", lambda selected=mode: selected)
            calls.clear()
            theme.refresh()
            assert {handle for handle, _ in calls} == {int(root.winId()), int(dialog.winId())}
            assert all(colors["dark"] == (mode == "dark") for _, colors in calls)
            if mode == "high-contrast":
                assert all(colors["background"] is None and colors["foreground"] is None for _, colors in calls)
    finally:
        for widget in (dialog, root, unrelated):
            widget.close()
