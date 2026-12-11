"""Read-only diagnostic presentation: definitions, display mapping and matching legends (r3 §15.2)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .canvas import FlowLayout, InspectionCanvas
from .context_combo import ContextComboBox
from .theme import role

MISSING_RGB = (90, 90, 90)
VIRIDIS = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_VIRIDIS)[:, 0, ::-1].copy()


class DiagnosticCanvas(InspectionCanvas):
    """Fit new maps after visible layout; manual inspection ends automatic fitting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._auto_fit = False
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_visible)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.actionTriggered.connect(self._stop_auto_fit)
            bar.sliderPressed.connect(self._stop_auto_fit)

    def request_fit(self) -> None:
        self._auto_fit = True
        self._fit_timer.start(0)

    def _fit_visible(self) -> None:
        if self._auto_fit and self.isVisible() and not self._base.pixmap().isNull():
            self.fit()

    def _stop_auto_fit(self, *_args) -> None:
        self._auto_fit = False
        self._fit_timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if self._auto_fit:
            self._fit_timer.start(0)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        if self._auto_fit:
            self._fit_timer.start(0)

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._stop_auto_fit()
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._stop_auto_fit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() in {Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                           Qt.Key.Key_PageUp, Qt.Key.Key_PageDown, Qt.Key.Key_Home, Qt.Key.Key_End}:
            self._stop_auto_fit()
        super().keyPressEvent(event)


@dataclass(frozen=True)
class Category:
    value: int
    label: str
    rgb: tuple[int, int, int]


@dataclass(frozen=True)
class Diagnostic:
    path: str
    name: str
    summary: str
    guide: str
    unit: str = ""
    low: str = ""
    high: str = ""
    missing: str = "No finite value recorded."
    categories: tuple[Category, ...] = ()

    @property
    def menu_text(self) -> str:
        return f"{self.name}: {self.summary}"


DIAGNOSTIC_MAPS = (
    Diagnostic("maps/appearance_spread.npy", "Appearance spread (p90 − p10)",
               "Brightness difference between the 90th and 10th percentiles of eligible observations.",
               "Higher values mean the observations differ more in brightness here. DN means digital intensity "
               "levels in the 8-bit source. Dark purple/blue shows less variation; yellow shows more.",
               "DN (intensity levels)", "Less brightness variation", "More brightness variation",
               "Fewer than three eligible observations; spread is undefined."),
    Diagnostic("maps/consensus_sample_count.npy", "Consensus sample count",
               "Number of eligible observations at each pixel.",
               "Exact duplicate frames count once. Higher counts mean more frames contribute at this location. "
               "A consensus sample requires at least three eligible observations.",
               "observations", "Fewer observations", "More observations"),
    Diagnostic("maps/consensus_validated_count.npy", "Validated-frame count",
               "Eligible consensus observations from reference or validated frames.",
               "Counts contributing frames whose saved geometry status is reference or validated, after local "
               "exclusions. Alignment is checked over larger regions, so small local shifts may remain.",
               "frames", "Fewer validated/reference frames", "More validated/reference frames"),
    Diagnostic("maps/local_alignment_status.png", "Local alignment status",
               "Recorded alignment category of the source supplying the best-region pixel.",
               "Measured includes reference/validated frames. Inferred lacks full validation; contradiction marks "
               "conflicting local alignment checks; ambiguous marks uncertain alignment. Each color labels a category.",
               categories=(Category(0, "No data", MISSING_RGB), Category(1, "Measured", (32, 144, 140)),
                           Category(2, "Inferred", (59, 82, 139)), Category(3, "Contradiction", (230, 97, 1)),
                           Category(4, "Ambiguous", (253, 231, 37)))),
    Diagnostic("maps/selected_quality.npy", "Selected source quality",
               "Quality score of the source actually supplying the best-region pixel.",
               "Higher scores mean the source scored better under the selection heuristic. Scores may be negative.",
               "score units", "Lower source score", "Higher source score",
               "No valid best-region sample, or its supplying source was not scored."),
    Diagnostic("maps/selection_margin.npy", "Selection margin",
               "Gap between the two highest eligible source scores in each region.",
               "Dark purple/blue = a smaller score gap (a closer contest); yellow = a larger gap. This compares "
               "scores before spatial source selection and pixel fallback, so it is not necessarily the final supplier's "
               "advantage. Zero means a tie.",
               "score units", "Smaller gap / closer scores", "Larger gap / wider separation",
               "Fewer than two eligible scored sources in this region; no comparison is defined."),
    Diagnostic("maps/single_source_fallback.png", "Single-source fallback",
               "Marks valid best-region pixels in regions with only one eligible scored source.",
               "Flagged pixels have no scored alternative in their region. Unflagged includes regions with multiple "
               "scored sources and pixels without a valid best-region sample.",
               categories=(Category(0, "Not flagged", (68, 1, 84)), Category(255, "Single source", (253, 231, 37)))),
    Diagnostic("maps/localized_alternative.png", "Localized alternative detail",
               "Marks regions where another source shows more localized fine detail; compare sources.",
               "Compare the original frames at flagged locations to see the difference. "
               "Invalid best-region pixels are unflagged.",
               categories=(Category(0, "Not flagged", (68, 1, 84)),
                           Category(255, "Compare another source", (253, 231, 37)))),
)
BY_PATH = {item.path: item for item in DIAGNOSTIC_MAPS}


@dataclass(frozen=True)
class DiagnosticDisplay:
    rgb: np.ndarray
    low: float | None = None
    high: float | None = None
    minimum: float | None = None
    maximum: float | None = None


def numeric_display(arr: np.ndarray) -> DiagnosticDisplay:
    """Preserve the original finite-value percentile transform, sharing its bounds with the legend."""
    a = arr.astype(np.float32)
    fin = np.isfinite(a)
    if not fin.any():
        return DiagnosticDisplay(np.full(a.shape + (3,), MISSING_RGB, np.uint8))
    lo, hi = np.percentile(a[fin], 1), np.percentile(a[fin], 99)
    n = np.zeros(a.shape, np.uint8)
    n[fin] = np.clip((a[fin] - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    rgb = VIRIDIS[n].copy()
    rgb[~fin] = MISSING_RGB
    return DiagnosticDisplay(rgb, float(lo), float(hi), float(a[fin].min()), float(a[fin].max()))


def render_diagnostic(spec: Diagnostic, arr: np.ndarray) -> DiagnosticDisplay:
    if not spec.categories:
        return numeric_display(arr)
    rgb = np.full(arr.shape + (3,), MISSING_RGB, np.uint8)
    for category in spec.categories:
        rgb[arr == category.value] = category.rgb
    return DiagnosticDisplay(rgb)


def number(value: float) -> str:
    return f"{value:.6g}"


class DiagnosticComboBox(ContextComboBox):
    """Full name: explanation in keyboard-selectable, wrapped popup rows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Diagnostic map")
        for spec in DIAGNOSTIC_MAPS:
            self.addItem(spec.menu_text, spec.path)


def _text(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    return label


class DiagnosticLegend(QWidget):
    """A visible numeric scale or categorical key outside the pannable/rotatable image."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.title = _text()
        self.bar = QLabel()
        self.bar.setScaledContents(True)
        self.bar.setFixedHeight(16)
        self.bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.ticks = QWidget()
        ticks = QHBoxLayout(self.ticks)
        ticks.setContentsMargins(0, 0, 0, 0)
        self.low, self.high = _text(), _text()
        self.high.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        ticks.addWidget(self.low, 1)
        ticks.addWidget(self.high, 1)
        self.keys = QWidget()
        self.key_layout = FlowLayout(self.keys)
        self.note = _text()
        role(self.note, "secondary")
        for widget in (self.title, self.bar, self.ticks, self.keys, self.note):
            layout.addWidget(widget)

    def _key(self, rgb: tuple[int, int, int], text: str, detail: str = "") -> None:
        row = QWidget()
        row.setToolTip(detail)
        row.setAccessibleDescription(detail)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 8, 0)
        swatch = QLabel()
        pixmap = QPixmap(18, 18)
        pixmap.fill(QColor(*rgb))
        swatch.setPixmap(pixmap)
        layout.addWidget(swatch)
        layout.addWidget(_text(text))
        self.key_layout.addWidget(row)
        row.show()

    def show_map(self, spec: Diagnostic, display: DiagnosticDisplay | None) -> None:
        while self.key_layout.count():
            old = self.key_layout.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.bar.hide()
        self.ticks.hide()
        self.title.setText("")
        self.note.setText("")
        self.note.setToolTip("")
        self.note.setAccessibleDescription("")
        if display is None:
            self.title.setText("Map unavailable in this run package.")
            return
        if spec.categories:
            self.title.setText("Category key")
            for category in spec.categories:
                self._key(category.rgb, f"{category.value}: {category.label}")
            return
        self._key(MISSING_RGB, "Gray: no value", spec.missing)
        if display.low is None:
            self.title.setText("No finite values — no numeric scale is available.")
            return
        lo, hi = display.low, display.high
        self.title.setText(f"Color scale · {spec.unit}")
        detail = ("Display bounds: 1st–99th percentiles of finite values; values outside these bounds use the "
                  "end colors. Each map scales separately. "
                  f"Full finite range: {number(display.minimum)} to {number(display.maximum)} {spec.unit}.")
        self.note.setToolTip(detail)
        self.note.setAccessibleDescription(detail)
        if display.minimum == display.maximum:
            self._key(tuple(int(v) for v in VIRIDIS[0]), f"All finite pixels = {number(lo)} {spec.unit}")
            self.note.setText("Constant map; color does not indicate variation.")
            return
        if hi - lo < 1e-9:
            self._key(tuple(int(v) for v in VIRIDIS[0]), f"Dark purple: ≤ {number(lo)}")
            self._key(tuple(int(v) for v in VIRIDIS[-1]), "Yellow: higher values",
                      "Yellow begins 1e-9 above the lower bound.")
            detail = "The percentile range is below 1e-9; the display uses this minimum span. " + detail
            self.note.setToolTip(detail)
            self.note.setAccessibleDescription(detail)
            self.note.setText(f"Nearly uniform display scale · Full range: "
                              f"{number(display.minimum)} to {number(display.maximum)} {spec.unit}")
            return
        image = QImage(VIRIDIS.data, 256, 1, 256 * 3, QImage.Format.Format_RGB888).copy()
        self.bar.setPixmap(QPixmap.fromImage(image))
        self.bar.setAccessibleName(f"Color scale from {number(lo)} to {number(hi)} {spec.unit}")
        self.bar.show()
        self.low.setText(f"≤ {number(lo)}\nDark purple/blue: {spec.low}")
        self.high.setText(f"≥ {number(hi)}\nYellow: {spec.high}")
        self.ticks.show()
        self.note.setText(f"Full range: {number(display.minimum)} to {number(display.maximum)} {spec.unit}")
