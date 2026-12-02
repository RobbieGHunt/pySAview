import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib.colors import to_hex
from PyQt6.QtCore import QPoint, Qt
from pySAview.core.curve_colors import DEFAULT_SHADE_RANGE, spin_palette
from pySAview.tests.test_processing_ui import scan
from pySAview.ui.colormap_range import ColormapRange
from pySAview.ui.scan_plot_view import ScanPlotView


def test_full_range_and_even_sampling():
    lo, hi = DEFAULT_SHADE_RANGE
    assert (lo, hi) == (0.35, 0.90)
    for i in range(5):
        p = spin_palette(i, 5)
        assert p["up"] == to_hex(colormaps["Reds"](lo + (hi - lo) * i / 4))
        p = spin_palette(i, 5, shade_range=(0.2, 0.8))
        assert p["down"] == to_hex(colormaps["Blues"](0.2 + 0.6 * i / 4))
        p_full = spin_palette(i, 5, shade_range=(0.0, 1.0))
        assert p_full["up"] == to_hex(colormaps["Reds"](i / 4))


def test_drag_handles_shared_and_data_unchanged(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan("1.nxs"))
    before = [c.y.copy() for c in view._current_curves]
    down = view.spin_style_controls["d"]["preview"]
    up = view.spin_style_controls["u"]["preview"]
    assert (down.low, down.high) == DEFAULT_SHADE_RANGE
    assert "Shared across spin channels." in down.toolTip()
    down.resize(215, 34)
    down.show()
    qtbot.mousePress(down, Qt.MouseButton.LeftButton, pos=QPoint(8, 22))
    qtbot.mouseMove(down, QPoint(58, 22))
    qtbot.mouseRelease(down, Qt.MouseButton.LeftButton, pos=QPoint(58, 22))
    assert 0 < down.low < down.high == pytest.approx(0.90)
    assert (up.low, up.high) == (down.low, down.high) == view.shade_range
    view.combo_up_colormap.setCurrentText("viridis")
    view.set_theme(True)
    assert (up.low, up.high) == view.shade_range
    assert up.colormap == "viridis"
    for c, original in zip(view._current_curves, before):
        np.testing.assert_array_equal(c.y, original)


def test_colormap_range_keyboard_accessibility_and_theme(qtbot):
    widget = ColormapRange()
    qtbot.addWidget(widget)
    widget.resize(220, 36)
    widget.show()
    qtbot.waitExposed(widget)

    assert widget.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert widget.accessibleName() == "Colormap shade range"
    assert "Shared across spin channels." in widget.toolTip()
    assert (widget.low, widget.high) == DEFAULT_SHADE_RANGE

    emitted: list[tuple[float, float]] = []
    widget.rangeChanged.connect(lambda lo, hi: emitted.append((lo, hi)))

    widget.setFocus()
    # Active handle starts at 'low'; Right nudges by +5%
    qtbot.keyClick(widget, Qt.Key.Key_Right)
    assert widget.low == pytest.approx(0.40)
    assert widget.high == pytest.approx(0.90)
    # Shift+Left nudges by -1%
    qtbot.keyClick(widget, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    assert widget.low == pytest.approx(0.39)

    # Space switches active handle to 'high'
    qtbot.keyClick(widget, Qt.Key.Key_Space)
    qtbot.keyClick(widget, Qt.Key.Key_Left)
    assert widget.low == pytest.approx(0.39)
    assert widget.high == pytest.approx(0.85)
    # Shift+Right nudges high by +1%
    qtbot.keyClick(widget, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert widget.high == pytest.approx(0.86)

    # Home resets to DEFAULT_SHADE_RANGE (0.35, 0.90)
    qtbot.keyClick(widget, Qt.Key.Key_Home)
    assert (widget.low, widget.high) == pytest.approx(DEFAULT_SHADE_RANGE)

    # Tab toggles active handle from low -> high
    qtbot.keyClick(widget, Qt.Key.Key_Space)  # back to low
    qtbot.keyClick(widget, Qt.Key.Key_Right)  # low = 0.40
    assert widget.low == pytest.approx(0.40)
    assert widget.focusNextPrevChild(True) is True  # switches low -> high and stays focused
    qtbot.keyClick(widget, Qt.Key.Key_Left)  # high = 0.85
    assert widget.high == pytest.approx(0.85)

    # End also resets to DEFAULT_SHADE_RANGE
    qtbot.keyClick(widget, Qt.Key.Key_End)
    assert (widget.low, widget.high) == pytest.approx(DEFAULT_SHADE_RANGE)
    assert len(emitted) >= 6

    # Light & Dark paint paths render cleanly when focused
    for dark in (False, True):
        widget.setTheme(dark)
        assert not widget.grab().isNull()
