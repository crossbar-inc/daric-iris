"""Advanced overrides panel (r3 §2.2, §2.4, §15.3; X1, X2).

Optional constraints on a full Auto rerun: excluded frames, a preferred alignment reference, a region of interest
(entered, or drawn on the Consensus tab) and a presentation-time interval. The rerun is recorded as user_adjusted with
what was applied; constraints never relax a provenance or verification check. This widget only collects choices; the
engine validates and applies them.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .canvas import FlowLayout
from .controls import BoundedComboBox, WrappingCheckBox, choice_row
from .controls import WrappingButton as QPushButton
from .numeric import IntegerSpinBox, RealSpinBox
from .theme import primary


def _frame_text(f: dict) -> str:
    t = f.get("time_ms")
    name = f"image {f['ordinal'] + 1}: {f['source_filename']}" if f.get("source_filename") else f"frame {f['ordinal']}"
    return name + (f" @ {t / 1000:.3f} s" if t is not None else "") + f" — {f.get('role') or 'not used'}"


class AdvancedPanel(QDialog):
    rerun_requested = Signal(dict)
    draw_roi_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced overrides")
        self.setModal(False)
        self.frames = QListWidget()  # checked = excluded by the operator
        self.frames.setMinimumHeight(170)
        self.reference = BoundedComboBox()
        self.roi_on = WrappingCheckBox("Restrict the region of interest")
        self.roi = [IntegerSpinBox() for _ in range(4)]  # x0, y0, x1, y1: native pixels, half-open
        self.roi_frame = BoundedComboBox()
        self.time_on = WrappingCheckBox("Limit to a time range (seconds, inclusive)")
        self.time_on.setToolTip("Frames presented outside this range are left out before the scene is chosen.")
        self.t0, self.t1 = RealSpinBox(), RealSpinBox()
        for s in (self.t0, self.t1):
            s.setDecimals(3)
            s.setRange(0.0, 1e7)
            s.setSuffix(" s")
        draw = QPushButton("Draw on the Consensus tab")
        draw.clicked.connect(lambda: self.draw_roi_requested.emit())
        rerun = QPushButton("Rerun with constraints")
        primary(rerun)
        rerun.clicked.connect(lambda: self.rerun_requested.emit(self.constraints()))
        clear = QPushButton("Clear (fully automatic)")
        clear.clicked.connect(self.clear)
        close = QPushButton("Close")
        close.clicked.connect(self.close)

        g_ex = QGroupBox("Leave out frames")
        lx = QVBoxLayout(g_ex)
        lx.addWidget(QLabel("Ticked frames are left out before the scene is chosen.", wordWrap=True))
        lx.addWidget(self.frames)
        g_ref = QGroupBox("Preferred reference frame")
        lr = QVBoxLayout(g_ref)
        lr.addWidget(self.reference)
        hint = QLabel("If the frame cannot be used, the run stops and says why.")
        hint.setWordWrap(True)
        lr.addWidget(hint)
        g_roi = QGroupBox("Region of interest")
        fr = QVBoxLayout(g_roi)
        fr.addWidget(self.roi_on)
        grid = self.roi_grid = QGridLayout()
        self.roi_labels = []
        for i, (label, spin) in enumerate(zip(("Left (x0)", "Top (y0)", "Right (x1)", "Bottom (y1)"), self.roi, strict=True)):
            text = QLabel(label)
            text.setBuddy(spin)
            spin.setAccessibleName(label)
            self.roi_labels.append(text)
            grid.addWidget(text, i // 2, (i % 2) * 2)
            grid.addWidget(spin, i // 2, (i % 2) * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        fr.addLayout(grid)
        roi_hint = QLabel("Native pixels; Right and Bottom are exclusive (x0 ≤ x < x1).")
        roi_hint.setWordWrap(True)
        fr.addWidget(roi_hint)
        fr.addWidget(choice_row("Pixels of frame", self.roi_frame))
        fr.addWidget(draw)
        g_t = QGroupBox("Time range")
        ft = QFormLayout(g_t)
        ft.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        ft.addRow(self.time_on)
        ft.addRow("From", self.t0)
        ft.addRow("To", self.t1)
        note = QLabel("<b>Rerun with constraints</b> runs the full automatic analysis again within these limits. The result "
                      "is marked <b>user_adjusted</b> and lists what you set. Safety checks always apply.")
        note.setWordWrap(True)
        buttons = FlowLayout()
        for b in (rerun, clear, close):
            buttons.addWidget(b)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setSpacing(12)
        lay.addWidget(g_ex, 1)
        lay.addWidget(g_ref)
        lay.addWidget(g_roi)
        lay.addWidget(g_t)
        lay.addWidget(note)
        self.scroll = QScrollArea()
        self.scroll.setWidget(body)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)
        outer.addWidget(self.scroll, 1)
        outer.addLayout(buttons)
        available = self.screen().availableGeometry()
        self.resize(min(680, available.width() - 32), min(820, available.height() - 64))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not hasattr(self, "roi_grid"):
            return
        needed = sum(self.roi_labels[i].sizeHint().width() + self.roi[i].minimumWidth() + 24 for i in (2, 3))
        pairs = 2 if self.scroll.viewport().width() - 48 >= needed else 1
        for i, (label, spin) in enumerate(zip(self.roi_labels, self.roi, strict=True)):
            self.roi_grid.addWidget(label, i // pairs, (i % pairs) * 2)
            self.roi_grid.addWidget(spin, i // pairs, (i % pairs) * 2 + 1)
        self.roi_grid.setColumnStretch(3, 1 if pairs == 2 else 0)


    def load(self, frames: list[dict], reference: int | None, size: tuple[int, int], roi: list[int] | None,
             current: dict | None) -> None:
        """Fill from an opened package: its frames (selection report), reference ordinal, frame size, ROI in the
        reference raster, and the constraints it was made with (if any)."""
        cur = current or {}
        width, height = size
        self.frames.clear()
        self.reference.clear()
        self.roi_frame.clear()
        self.reference.addItem("Automatic (no preference)", None)
        excluded = set(cur.get("exclude", []))
        for f in frames:
            item = QListWidgetItem(_frame_text(f))
            item.setData(Qt.ItemDataRole.UserRole, int(f["ordinal"]))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if f["ordinal"] in excluded else Qt.CheckState.Unchecked)
            item.setToolTip(f.get("screening") or f.get("selection_reason") or "")
            self.frames.addItem(item)
            self.reference.addItem(_frame_text(f), int(f["ordinal"]))
            self.roi_frame.addItem(_frame_text(f), int(f["ordinal"]))
        self.reference.setCurrentIndex(max(0, self.reference.findData(cur.get("reference"))) if "reference" in cur else 0)
        for i, s in enumerate(self.roi):
            s.setRange(0, width if i % 2 == 0 else height)
        if cur.get("roi"):
            self.set_roi(cur["roi"], cur.get("roi_frame", reference))
        else:
            if roi:
                for s, v in zip(self.roi, roi, strict=True):
                    s.setValue(int(v))
            self.roi_frame.setCurrentIndex(max(0, self.roi_frame.findData(reference)))
            self.roi_on.setChecked(False)
        times = [f["time_ms"] for f in frames if f.get("time_ms") is not None]
        for control in (self.time_on, self.t0, self.t1):
            control.setEnabled(bool(times))
            control.setToolTip("PNG collections use image numbers, not timestamps." if not times else "")
        if "time_interval_ms" in cur:
            a, b = cur["time_interval_ms"]
            self.t0.setValue(a / 1000)
            self.t1.setValue(b / 1000)
            self.time_on.setChecked(True)
        else:
            self.t0.setValue(min(times) / 1000 if times else 0.0)
            self.t1.setValue(max(times) / 1000 if times else 0.0)
            self.time_on.setChecked(False)

    def set_roi(self, rect, frame: int | None) -> None:
        for s, v in zip(self.roi, rect, strict=True):
            s.setValue(int(v))
        idx = self.roi_frame.findData(frame)
        if idx >= 0:
            self.roi_frame.setCurrentIndex(idx)
        self.roi_on.setChecked(True)

    def excluded(self) -> list[int]:
        return [self.frames.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.frames.count())
                if self.frames.item(i).checkState() == Qt.CheckState.Checked]

    def constraints(self) -> dict:
        uc: dict = {}
        if self.excluded():
            uc["exclude"] = self.excluded()
        if self.reference.currentData() is not None:
            uc["reference"] = int(self.reference.currentData())
        if self.roi_on.isChecked():
            uc["roi"] = [s.value() for s in self.roi]
            if self.roi_frame.currentData() is not None:
                uc["roi_frame"] = int(self.roi_frame.currentData())
        if self.time_on.isChecked():
            uc["time_interval_ms"] = [round(self.t0.value() * 1000.0, 3), round(self.t1.value() * 1000.0, 3)]
        return uc

    def clear(self) -> None:
        for i in range(self.frames.count()):
            self.frames.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.reference.setCurrentIndex(0)
        self.roi_on.setChecked(False)
        self.time_on.setChecked(False)
