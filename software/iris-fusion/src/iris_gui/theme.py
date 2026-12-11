"""Shared presentation roles with a saved app appearance and native high-contrast fallback.

Only IRIS windows receive local colors; the system retains the application palette.
Scientific image pixels are unchanged. Native OS dialogs retain the system style.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QLabel, QMenuBar, QMessageBox, QPushButton, QTextBrowser, QWidget

from .window_frame import apply_titlebar


@dataclass(frozen=True)
class Colors:
    background: str
    panel: str
    text: str
    secondary: str
    border: str
    primary: str
    primary_text: str
    hover: str
    pressed: str
    success: str
    warning: str
    error: str


LIGHT = Colors("#f3f5f7", "#ffffff", "#17212b", "#52606d", "#7a8795", "#245fba", "#ffffff",
               "#1d529f", "#17427f", "#166534", "#92400e", "#b42318")
DARK = Colors("#171b20", "#20252b", "#e8edf2", "#b4bec9", "#788593", "#91baff", "#132337",
              "#abc9ff", "#7ca9ef", "#7ddea3", "#f4c27a", "#ff9c91")
BADGE_SOURCE = "source"
BADGE_DERIVED = "processed"
BADGE_PROBLEM = "problem"
BASE_FONT_PT = 12


def contrast(foreground: str, background: str) -> float:
    def luminance(value: str) -> float:
        c = QColor(value)
        components = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
                      for v in (c.redF(), c.greenF(), c.blueF())]
        return sum(v * w for v, w in zip(components, (0.2126, 0.7152, 0.0722), strict=True))
    a, b = sorted((luminance(foreground), luminance(background)))
    return (b + 0.05) / (a + 0.05)


class Theme(QObject):
    changed = Signal()

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        # Keep font inheritance working after applying window styles, including
        # live OS/application font changes and window-local accessibility sizing.
        app.setAttribute(Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles, True)
        self.mode = "native"
        self.preference = "system"
        self._queued = False
        hints = app.styleHints()
        hints.colorSchemeChanged.connect(self.schedule)
        hints.accessibility().contrastPreferenceChanged.connect(self.schedule)
        app.installEventFilter(self)
        self.refresh()

    def appearance(self) -> str:
        hints = self.app.styleHints()
        if hints.accessibility().contrastPreference() == Qt.ContrastPreference.HighContrast:
            return "high-contrast"
        if self.preference in {"light", "dark"}:
            return self.preference
        fallback = "dark" if self.app.palette().color(QPalette.ColorRole.Window).lightness() < 128 else "light"
        return {Qt.ColorScheme.Light: "light", Qt.ColorScheme.Dark: "dark"}.get(hints.colorScheme(), fallback)

    def set_preference(self, preference: str) -> None:
        self.preference = preference if preference in {"system", "light", "dark"} else "system"
        self.refresh()

    @property
    def colors(self) -> Colors:
        return DARK if self.mode == "dark" else LIGHT

    def schedule(self, *_args) -> None:
        if not self._queued:
            self._queued = True
            QTimer.singleShot(0, self.refresh)

    def eventFilter(self, obj, event):  # noqa: N802
        if event.type() == QEvent.Type.Show and isinstance(obj, QMessageBox):
            for button in obj.buttons():
                button.setMinimumHeight(32)
        if event.type() in {QEvent.Type.ApplicationPaletteChange, QEvent.Type.ApplicationFontChange, QEvent.Type.FontChange}:
            self.schedule()
        if event.type() in {QEvent.Type.Show, QEvent.Type.WinIdChange} and isinstance(obj, QWidget) and obj.isWindow():
            if self.owns_window(obj):
                self.schedule()
        return False

    @staticmethod
    def owns_window(widget: QWidget) -> bool:
        owner = widget
        while owner is not None:
            if owner.property("irisRole") == "window":
                return True
            owner = owner.parentWidget()
        return False

    def style_frame(self, widget: QWidget) -> None:
        if (self.app.platformName() != "windows" or not self.owns_window(widget)
                or widget.windowType() not in {Qt.WindowType.Window, Qt.WindowType.Dialog, Qt.WindowType.Tool}
                or widget.windowFlags() & Qt.WindowType.FramelessWindowHint):
            return
        handle = int(widget.internalWinId())  # Never create a native handle merely to theme a widget.
        if not handle:
            return
        native = self.mode in {"native", "high-contrast"}
        background, foreground = (None, None) if native else (self.colors.background, self.colors.text)
        applied = apply_titlebar(handle, dark=self.mode == "dark", background=background, foreground=foreground)
        widget.setProperty("irisFrameTheme", {"mode": self.mode, "background": background,
                                              "foreground": foreground, "applied": applied})

    def refresh(self) -> None:
        self._queued = False
        self.mode = self.appearance()
        for widget in self.app.allWidgets():
            if widget.property("irisRole"):
                self.style(widget)
            if getattr(widget, "_iris_html", None) is not None:
                self.render_html(widget)
        for widget in self.app.topLevelWidgets():
            self.style_frame(widget)
        self.changed.emit()

    def color(self, role: str) -> str:
        if self.mode in {"native", "high-contrast"}:
            return self.app.palette().color(QPalette.ColorRole.WindowText).name()
        return getattr(self.colors, role)

    def style(self, widget: QWidget) -> None:
        role = widget.property("irisRole")
        native = self.mode in {"native", "high-contrast"}
        c = self.colors
        css = ""
        if role == "window":
            palette = QPalette() if native else QPalette(self.app.palette())
            if not native:
                for color_role, value in (
                    (QPalette.ColorRole.Window, c.background), (QPalette.ColorRole.WindowText, c.text),
                    (QPalette.ColorRole.Base, c.panel), (QPalette.ColorRole.AlternateBase, c.background),
                    (QPalette.ColorRole.Text, c.text), (QPalette.ColorRole.Button, c.panel),
                    (QPalette.ColorRole.ButtonText, c.text), (QPalette.ColorRole.Highlight, c.primary),
                    (QPalette.ColorRole.HighlightedText, c.primary_text),
                ):
                    palette.setColor(color_role, QColor(value))
            if widget.palette() != palette:
                widget.setPalette(palette)
        if role in {"secondary", "inspector", "heading", "menu"}:
            font = QFont(widget.parentWidget().font() if widget.parentWidget() else self.app.font())
            if role in {"secondary", "inspector"}:
                font.setPointSizeF(max(11.0, font.pointSizeF() - 1))
            if role == "heading":
                font.setPointSizeF(font.pointSizeF() + 1)
                font.setWeight(QFont.Weight.DemiBold)
            if widget.font() != font:
                widget.setFont(font)
        if role == "window" and not native:
            assets = (Path(__file__).parent / "assets").as_posix()
            ink = "light" if self.mode == "dark" else "dark"
            check = "dark" if self.mode == "dark" else "light"
            # Only IRIS windows opt in. No application palette or scientific canvas changes.
            # Native tab-scroll arrows need their original compact geometry.
            buttons = ("QPushButton", "QToolButton#irisDisclosure", "QToolButton#overlaySwatch", "QToolButton#expandView",
                       "QToolButton#sourceExpand")
            def selectors(state: str = "") -> str:
                return ", ".join(button + state for button in buttons)
            css = (
                f"QMainWindow, QDialog {{background:{c.background};color:{c.text};}}"
                f"QWidget[irisSurface='panel'] {{background:{c.panel};}}"
                f"QFrame#sourceSummary {{background:{c.background};border:1px solid {c.border};border-radius:8px;}}"
                f"QLabel, QCheckBox, QRadioButton {{color:{c.text};}}"
                f"{selectors()} {{background:{c.panel};color:{c.text};border:1px solid {c.border};"
                "border-radius:8px;padding:6px 12px;min-height:20px;}"
                f"{selectors(':hover')} {{background:{c.background};border-color:{c.primary};}}"
                f"{selectors(':checked')} {{background:{c.primary};color:{c.primary_text};"
                f"border-color:{c.primary};}}"
                f"{selectors(':focus')} {{border:2px solid {c.primary};padding:5px 11px;}}"
                f"{selectors(':disabled')} {{color:{c.secondary};background:{c.background};}}"
                "QToolButton#overlaySwatch {padding:2px;}"
                "QToolButton#overlaySwatch:focus {padding:1px;}"
                "QToolButton#sourceExpand {padding:2px;border-radius:4px;min-height:0px;}"
                "QToolButton#sourceExpand:focus {padding:1px;}"
                f"QComboBox, QLineEdit, QAbstractSpinBox {{background:{c.panel};color:{c.text};"
                f"border:1px solid {c.border};border-radius:8px;padding:5px 8px;min-height:20px;}}"
                "QComboBox {padding-right:32px;}"
                "QComboBox::drop-down {subcontrol-origin:border;subcontrol-position:top right;width:28px;border:none;}"
                f"QComboBox::down-arrow {{image:url('{assets}/chevron-down-{ink}.png');width:12px;height:8px;}}"
                f"QComboBox QAbstractItemView {{background:{c.panel};color:{c.text};border:1px solid {c.border};"
                f"selection-background-color:{c.primary};selection-color:{c.primary_text};outline:0;}}"
                "QAbstractSpinBox {padding-right:28px;}"
                "QAbstractSpinBox::up-button {subcontrol-origin:border;subcontrol-position:top right;"
                "width:24px;border:none;border-top-right-radius:8px;}"
                "QAbstractSpinBox::down-button {subcontrol-origin:border;subcontrol-position:bottom right;"
                "width:24px;border:none;border-bottom-right-radius:8px;}"
                f"QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{background:{c.background};}}"
                f"QAbstractSpinBox::up-arrow {{image:url('{assets}/chevron-up-{ink}.png');width:10px;height:6px;}}"
                f"QAbstractSpinBox::down-arrow {{image:url('{assets}/chevron-down-{ink}.png');width:10px;height:6px;}}"
                f"QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {{border-color:{c.primary};}}"
                f"QAbstractSpinBox QLineEdit {{border:none;padding:0px;min-height:0px;}}"
                f"QCheckBox::indicator, QRadioButton::indicator {{width:16px;height:16px;border:1px solid {c.border};"
                f"background:{c.panel};}}"
                "QCheckBox::indicator {border-radius:4px;}"
                "QRadioButton::indicator {border-radius:9px;}"
                f"QCheckBox::indicator:checked, QRadioButton::indicator:checked {{background:{c.primary};border-color:{c.primary};}}"
                f"QCheckBox::indicator:checked {{image:url('{assets}/check-{check}.png');}}"
                f"QCheckBox::indicator:hover, QRadioButton::indicator:hover {{border-color:{c.primary};}}"
                f"QTextEdit, QPlainTextEdit, QTextBrowser {{background:{c.panel};color:{c.text};"
                "border:none;padding:4px;}"
                f"QGroupBox {{border:1px solid {c.border};border-radius:6px;margin-top:12px;padding:12px 8px 8px;}}"
                "QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 4px;}"
                f"QTabWidget::pane {{border:none;background:{c.panel};}}"
                f"QTabBar::tab {{background:{c.background};color:{c.secondary};border:none;"
                "border-bottom:3px solid transparent;padding:9px 12px;}"
                f"QTabBar::tab:selected {{background:{c.panel};color:{c.text};border-bottom-color:{c.primary};}}"
                f"QTabBar::tab:hover {{color:{c.text};}}"
                f"QSplitter::handle {{background:{c.background};}}"
                f"QProgressBar {{border:1px solid {c.border};border-radius:4px;text-align:center;"
                f"background:{c.panel};color:{c.text};}}"
                f"QProgressBar::chunk {{background:{c.primary};}}"
                f"QSlider::groove:horizontal {{height:4px;background:{c.border};border-radius:2px;}}"
                f"QSlider::sub-page:horizontal {{background:{c.primary};border-radius:2px;}}"
                f"QSlider::handle:horizontal {{background:{c.primary};width:16px;margin:-6px 0;border-radius:8px;}}"
            )
        elif role == "menu" and not native:
            # Windows' native menu painter can use the OS menu font even when
            # Qt reports the requested font. Paint the text with our menu role.
            corner = widget.cornerWidget(Qt.Corner.TopRightCorner) if isinstance(widget, QMenuBar) else None
            menu_padding = max(4, (corner.sizeHint().height() - widget.fontMetrics().height()) // 2) if corner else 4
            css = (f"QMenuBar {{background:{c.background};color:{c.text};}}"
                   f"QMenu {{background:{c.panel};color:{c.text};border:1px solid {c.border};}}"
                   f"QMenuBar::item {{padding:{menu_padding}px 12px;background:transparent;color:{c.text};}}"
                   f"QMenu::item {{padding:6px 16px;background:transparent;color:{c.text};}}"
                   f"QMenuBar::item:selected, QMenu::item:selected {{background:{c.primary};color:{c.primary_text};}}")
        elif role == "navigation" and not native:
            css = (f"QPushButton {{border:none;border-bottom:3px solid transparent;border-radius:0;"
                   f"background:{c.panel};color:{c.secondary};padding:6px 12px;font-weight:600;}}"
                   f"QPushButton:checked {{color:{c.primary};border-bottom-color:{c.primary};}}"
                   f"QPushButton:hover {{background:{c.background};}}"
                   f"QPushButton:focus {{border:1px solid {c.primary};border-bottom-width:3px;padding:5px 11px;}}")
        elif role == "primary":
            widget.setMinimumHeight(36)
            if not native:
                css = (f"QPushButton {{background:{c.primary}; color:{c.primary_text}; border:2px solid {c.primary};"
                       "border-radius:8px; padding:5px 12px; font-weight:600;}"
                       f"QPushButton:hover {{background:{c.hover};border-color:{c.hover};}}"
                       f"QPushButton:pressed, QPushButton:checked {{background:{c.pressed};border-color:{c.pressed};}}"
                       f"QPushButton:focus {{border-color:{c.primary_text};}}"
                       f"QPushButton:disabled {{background:{c.panel};color:{c.secondary};border-color:{c.border};}}")
        elif role in {"source", "processed", "problem"}:
            if not native:
                bg, fg = ("#b42318", "#ffffff") if role == "problem" else (c.background, c.secondary)
                css = f"padding:4px 8px; border-radius:6px; background:{bg};color:{fg};"
        elif role in {"secondary", "success", "warning", "error"}:
            if not native:
                css = f"color:{self.color(role)};"
        elif role == "activity" and not native:
            css = f"QFrame#activity {{border:none;border-left:3px solid {c.primary};padding-left:8px;}}"
        if widget.styleSheet() != css:
            widget.setStyleSheet(css)

    def render_html(self, widget: QLabel | QTextBrowser) -> None:
        text = widget._iris_html
        for role in ("secondary", "success", "warning", "error"):
            text = text.replace(f"@iris-{role}@", self.color(role))
        if isinstance(widget, QTextBrowser):
            bar = widget.verticalScrollBar()
            pos = bar.value()
            widget.setHtml(text)
            bar.setValue(pos)
        else:
            widget.setText(text)


def ensure_theme() -> Theme:
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("create QApplication before IRIS widgets")
    if not hasattr(app, "_iris_theme"):
        font = app.font()
        if 0 < font.pointSizeF() < BASE_FONT_PT:
            font.setPointSizeF(BASE_FONT_PT)
            app.setFont(font)
        app._iris_theme = Theme(app)
    return app._iris_theme


def role(widget: QWidget, name: str) -> QWidget:
    widget.setProperty("irisRole", name)
    ensure_theme().style(widget)
    return widget


def badge(widget: QLabel, text: str, kind: str, tooltip: str = "") -> None:
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setText(text)
    widget.setToolTip(tooltip)
    role(widget, kind)


def semantic_html(widget: QLabel | QTextBrowser, template: str, *, append: bool = False) -> None:
    widget._iris_html = (getattr(widget, "_iris_html", "") if append else "") + template
    ensure_theme().render_html(widget)


def primary(button: QPushButton) -> QPushButton:
    role(button, "primary")
    return button
