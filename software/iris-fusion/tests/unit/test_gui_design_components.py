"""IRIS-040 DP-01: formatted inner text fit, flow geometry, column alignment and semantic themes."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QLocale, QPoint, Qt
from PySide6.QtGui import QFontMetricsF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QStyle, QStyleOptionFrame, QVBoxLayout, QWidget

from iris_gui.canvas import FlowLayout
from iris_gui.controls import BoundedComboBox, WrappingButton, WrappingCheckBox, choice_row
from iris_gui.numeric import CompactRealSpinBox, IntegerSpinBox, RealSpinBox
from iris_gui.theme import DARK, LIGHT, badge, contrast, ensure_theme, primary, semantic_html
from iris_gui.viewing_aid import ViewingAidControls
from iris_gui.widgets import ValueSlider


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def settle(app):
    for _ in range(8):
        app.processEvents()


@pytest.mark.parametrize("locale", ["en_US", "fr_FR", "ar_EG"])
def test_numeric_editors_fit_formatted_extrema_after_geometry_changes(app, locale):
    host = QWidget()
    layout = QVBoxLayout(host)
    spin = RealSpinBox()
    spin.setRange(-10000000.125, 10000000.875)
    spin.setDecimals(3)
    spin.setSuffix(" s")
    spin.setLocale(QLocale(locale))
    spin.setGroupSeparatorShown(True)
    layout.addWidget(spin)
    integer = IntegerSpinBox()
    integer.setRange(0, 12000)  # valid 12,000 × 1,000 raster below the 50 MP decoder ceiling
    layout.addWidget(integer)
    changes = []
    spin.valueChanged.connect(changes.append)
    host.show()
    for size in (11.25, 17.0):
        font = host.font()
        font.setPointSizeF(size)
        host.setFont(font)
        for value in (spin.minimum(), spin.maximum()):
            spin.setValue(value)
            integer.setValue(12000)
            settle(app)
            for s in (spin, integer):
                option = QStyleOptionFrame()
                s.lineEdit().initStyleOption(option)
                inner = s.lineEdit().style().subElementRect(QStyle.SubElement.SE_LineEditContents,
                                                           option, s.lineEdit()).width() - 4
                assert QFontMetricsF(s.font()).horizontalAdvance(s.text()) <= inner, (s.text(), inner)
    assert changes == [spin.minimum(), spin.maximum(), spin.minimum(), spin.maximum()]
    width = spin.minimumWidth()
    spin.setPrefix("Time ")
    spin.setRange(-100000000.5, 100000000.5)
    settle(app)
    assert spin.minimumWidth() > width
    host.close()


@pytest.mark.parametrize("locale", ["en_US", "fr_FR", "ar_EG"])
def test_compact_numeric_editor_grows_for_actual_values_without_losing_precision(app, locale):
    host = QWidget()
    layout = QVBoxLayout(host)
    spin = CompactRealSpinBox(-999.999)
    spin.setRange(-1e7, 1e7)
    spin.setDecimals(3)
    spin.setSuffix(" px")
    spin.setLocale(QLocale(locale))
    spin.setGroupSeparatorShown(True)
    layout.addWidget(spin)
    host.show()
    changes = []
    spin.valueChanged.connect(changes.append)
    for size in (12, 18):
        font = host.font()
        font.setPointSizeF(size)
        host.setFont(font)
        spin.setValue(0)
        settle(app)
        compact = spin.sizeHint().width()
        for value in (spin.minimum(), spin.maximum(), -1234.567):
            spin.setValue(value)
            host.resize(host.sizeHint())
            settle(app)
            option = QStyleOptionFrame()
            spin.lineEdit().initStyleOption(option)
            inner = spin.lineEdit().style().subElementRect(QStyle.SubElement.SE_LineEditContents,
                                                           option, spin.lineEdit()).width() - 4
            assert QFontMetricsF(spin.font()).horizontalAdvance(spin.text()) <= inner
            assert spin.value() == value and spin.decimals() == 3
            assert spin.sizeHint().width() >= compact
            if value == spin.minimum():
                assert spin.sizeHint().width() > compact
    assert changes == [-1e7, 1e7, -1234.567, 0, -1e7, 1e7, -1234.567]
    host.close()


def test_slider_reflow_and_range_changes_do_not_submit_values(app):
    slider = ValueSlider(0.4, 3.0, 1.0, 0.1, suffix=" px")
    changes = []
    slider.valueChanged.connect(changes.append)
    slider.show()
    slider.setRange(0.3, 8.0)
    font = slider.font()
    font.setPointSizeF(18)
    slider.setFont(font)
    slider.resize(slider.box.minimumWidth() + 12, 120)
    settle(app)
    assert slider.value() == 1.0 and changes == []
    assert slider.box.geometry().top() > slider.slider.geometry().bottom()
    slider.box.setValue(4.0)
    assert changes == [4.0] and slider.value() == 4.0
    slider.close()


def test_wrapping_checkbox_keeps_native_keyboard_and_pointer_actions(app):
    checkbox = WrappingCheckBox("Enable a deliberately long caption with all its words available to the operator")
    checkbox.resize(210, checkbox.heightForWidth(210))
    checkbox.show()
    checkbox.setFocus()
    settle(app)
    assert checkbox.height() >= 60 and checkbox.accessibleName() == checkbox.text()
    QTest.keyClick(checkbox, Qt.Key.Key_Space)
    assert checkbox.isChecked()
    QTest.mouseClick(checkbox, Qt.MouseButton.LeftButton, pos=QPoint(100, checkbox.height() - 6))
    assert not checkbox.isChecked()
    checkbox.close()


def test_flow_centers_mixed_heights_and_bounds_an_oversized_child(app):
    host = QWidget()
    flow = FlowLayout(host, spacing=8)
    small = QPushButton("Fit")
    small.setFixedSize(64, 32)
    tall = QPushButton("Tall")
    tall.setFixedSize(72, 48)
    combo = BoundedComboBox()
    combo.addItem("Long view " * 50)
    group = choice_row("View:", combo)
    flow.addWidget(small)
    flow.addWidget(tall)
    flow.addWidget(group)
    host.resize(210, 220)
    host.show()
    settle(app)
    assert abs(small.geometry().center().y() - tall.geometry().center().y()) <= 1
    assert group.geometry().right() < host.width()
    assert combo.geometry().right() < group.width()
    assert group.y() > tall.geometry().bottom()
    assert combo.accessibleDescription() == "Long view " * 50
    host.close()


def test_option_numeric_and_label_columns_align_and_stack(app):
    controls = ViewingAidControls()
    controls.set_values({"gamma": 2, "clahe": {"clip_limit": 4, "tile_px": 512},
                         "unsharp": {"amount": 4, "sigma": 8, "threshold": 0.05}, "advanced": True})
    controls.resize(420, 650)
    controls.show()
    settle(app)
    sliders = controls.findChildren(ValueSlider)
    edges = [s.box.mapTo(controls, QPoint()).x() for s in sliders]
    assert max(edges) - min(edges) <= 1, edges
    before = controls.params()
    controls.resize(200, 950)
    settle(app)
    assert controls.params() == before
    assert all(s.width() <= controls.width() for s in sliders)
    for s in sliders:
        assert s.box.mapTo(controls, QPoint()).x() + s.box.width() <= controls.width()
    controls.close()


@pytest.mark.parametrize("colors", [LIGHT, DARK])
def test_all_declared_normal_text_and_control_pairs_have_contrast(colors):
    for foreground in (colors.text, colors.secondary, colors.success, colors.warning, colors.error):
        for background in (colors.panel, colors.background):
            assert contrast(foreground, background) >= 4.5
    for background in (colors.primary, colors.hover, colors.pressed):
        assert contrast(colors.primary_text, background) >= 4.5
    assert contrast("#ffffff", "#b42318") >= 4.5
    assert contrast(colors.border, colors.panel) >= 3


def test_repeated_theme_transitions_preserve_palette_and_update_live_roles(app, monkeypatch):
    theme = ensure_theme()
    label, status, action = QLabel(), QLabel(), primary(QPushButton("Save view"))
    badge(label, "Processed viewing aid", "processed")
    semantic_html(status, "<b style='color:@iris-warning@'>Warning remains textual</b>")
    native_palette = app.palette()
    for mode in ("light", "dark", "high-contrast", "light", "dark", "light"):
        monkeypatch.setattr(theme, "appearance", lambda m=mode: m)
        theme.refresh()
        assert app.palette() == native_palette
        assert "@iris-" not in status.text() and "Warning remains textual" in status.text()
        if mode == "high-contrast":
            assert label.styleSheet() == action.styleSheet() == ""
        else:
            assert theme.colors.background in label.styleSheet()
            assert theme.colors.secondary in label.styleSheet()
            assert theme.colors.primary in action.styleSheet()
        later = QLabel()
        badge(later, "Recorded source view", "source")
        assert (later.styleSheet() == "") == (mode == "high-contrast")
        later.close()
    for widget in (label, status, action):
        widget.close()


def test_long_action_wraps_and_preserves_press_release_and_keyboard(app):
    button = WrappingButton("Hold to compare with the unchanged source composite")
    button.resize(170, button.heightForWidth(170))
    button.show()
    button.setFocus()
    actions = []
    button.pressed.connect(lambda: actions.append("pressed"))
    button.released.connect(lambda: actions.append("released"))
    settle(app)
    assert button.height() > 32
    QTest.keyPress(button, Qt.Key.Key_Space)
    assert button.isDown() and actions == ["pressed"]
    QTest.keyRelease(button, Qt.Key.Key_Space)
    assert not button.isDown() and actions == ["pressed", "released"]
    button.setEnabled(False)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert actions == ["pressed", "released"]
    button.close()


def test_short_actions_use_one_line_at_preferred_width_and_reload_updates_accessibility(app):
    for text in ("Select movie…", "Hold to show reference", "Analyze && Fuse"):
        button = WrappingButton(text)
        button.resize(button.sizeHint())
        button.show()
        settle(app)
        assert button.heightForWidth(button.width()) <= max(36, button.fontMetrics().height() + 12)
        button.close()
    combo = BoundedComboBox()
    combo.addItems(["First", "Long saved view " * 20])
    combo.show()
    settle(app)
    combo.blockSignals(True)
    combo.setCurrentIndex(1)
    combo.blockSignals(False)
    combo.update()
    settle(app)
    assert combo.accessibleDescription() == combo.currentText()
    combo.close()


@pytest.mark.parametrize("scheme", [Qt.ColorScheme.Light, Qt.ColorScheme.Dark])
def test_checked_wrapping_button_uses_the_native_label_foreground(app, scheme):
    previous = app.styleHints().colorScheme()
    app.styleHints().setColorScheme(scheme)
    QTest.qWait(50)
    host = QWidget()
    normal, wrapped = QPushButton("Adjust", host), WrappingButton("Adjust", host)
    host.resize(300, 160)
    for i, button in enumerate((normal, wrapped)):
        button.setGeometry(10, 10 + i * 50, 200, 40)
        button.setCheckable(True)
        button.setChecked(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    host.show()
    QTest.mouseMove(host, QPoint(280, 140))
    settle(app)
    # Compare rendered glyphs to the platform's own button rather than assuming a palette role.
    # In Windows dark appearance the checked accent surface needs black, although ButtonText is white.
    rect = normal.rect().adjusted(30, 8, -30, -8)
    assert normal.grab().toImage().copy(rect) == wrapped.grab().toImage().copy(rect)
    host.close()
    app.styleHints().setColorScheme(previous)
