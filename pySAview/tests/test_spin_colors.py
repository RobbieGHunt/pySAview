import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib.colors import to_hex, to_rgb
from pySAview.core.curve_colors import (
    DATASET_SYMBOLS,
    DEFAULT_SHADE_RANGE,
    DEFAULT_SPIN_FAMILY_SYMBOLS,
    palette_range,
    spin_palette,
)
from pySAview.tests.test_processing_ui import scan
from pySAview.core.models import ReducedChannelData, ReducedScanInfo, ScanData, ScanMetadata, ScanVariable
from pySAview.ui.scan_plot_view import ScanPlotView
from PyQt6.QtCore import Qt


def test_independent_spin_line_and_marker_styles(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    data = scan()
    data.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
    view.add_scan(data)
    view.chk_log_y.setChecked(False)
    tabs = [view.control_tabs.tabText(i) for i in range(view.control_tabs.count())]
    assert tabs == ["Data & Processing", "Reduction", "Chart Display Options"]
    controls = view.spin_style_controls["u"]
    controls["line_style"].setCurrentIndex(controls["line_style"].findData("dashed"))
    controls["line_width"].setValue(4)
    controls["marker_size"].setValue(11)
    plots = {item.name(): item for item in view.plot_widget.listDataItems()}
    up = plots["u (OFF)"]
    down = plots["d (ON)"]
    assert up.opts["pen"].style() == Qt.PenStyle.DashLine
    assert up.opts["pen"].widthF() == 4
    assert up.opts["symbolSize"] == 11
    assert up.opts["symbol"] == "o"
    assert down.opts["pen"].style() == Qt.PenStyle.SolidLine
    assert down.opts["pen"].widthF() == 2
    assert down.opts["symbolSize"] == 5
    assert down.opts["symbol"] == "s"
    controls["marker_size"].setValue(0)
    up = next(item for item in view.plot_widget.listDataItems() if item.name() == "u (OFF)")
    assert up.opts["symbol"] is None


def test_default_spin_colors_follow_superadam_convention():
    assert DEFAULT_SHADE_RANGE == (0.35, 0.90)
    assert palette_range(False) == (0.35, 0.90)
    assert palette_range(True) == (0.35, 0.90)
    mid = 0.35 + 0.55 * 0.5
    palette = spin_palette()
    assert palette["up"] == to_hex(colormaps["Reds"](mid))
    assert palette["down"] == to_hex(colormaps["Blues"](mid))
    # 2-scan overlay samples 0.35 and 0.90 — avoiding near-white (0.0) and near-black (1.0)
    two_first = spin_palette(0, 2)
    two_second = spin_palette(1, 2)
    assert two_first["up"] == to_hex(colormaps["Reds"](0.35))
    assert two_second["up"] == to_hex(colormaps["Reds"](0.90))
    assert two_first["up"] != to_hex(colormaps["Reds"](0.0))
    assert two_second["up"] != to_hex(colormaps["Reds"](1.0))
    for dark in [False, True]:
        shades = [spin_palette(i, 12, dark=dark) for i in range(12)]
        assert len({p["up"] for p in shades}) == 12
        assert len({p["down"] for p in shades}) == 12


def test_spin_symbols_picker_and_symbol_mode_raw_and_reduced(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    assert view.shade_range == DEFAULT_SHADE_RANGE
    assert view.combo_symbol_mode.currentData() == "spin"

    # Default per-spin symbols in Chart Display Options
    for family, expected in DEFAULT_SPIN_FAMILY_SYMBOLS.items():
        assert view.spin_style_controls[family]["symbol"].currentData() == expected

    # 4-channel raw scan verifies distinct defaults: uu='o', dd='s', ud='t1', du='d'
    raw = scan("four_ch.nxs")
    n = 8
    raw.variables["th"].data = np.linspace(0.2, 1.6, n)
    raw.variables["Detector1"].data = np.linspace(100.0, 20.0, n)
    raw.variables["ROI_Counts"] = ScanVariable(5, "ROI_Counts", "ROI", "counts", "", 0, False, np.linspace(100.0, 20.0, n))
    raw.variables["Monitor1"].data = np.full(n, 1000.0)
    raw.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([1, 1, 0, 0, 1, 1, 0, 0]))
    raw.variables["Flipper2"] = ScanVariable(4, "Flipper2", "F2", "", "", 0, False, np.array([1, 0, 0, 1, 1, 0, 0, 1]))
    view.add_scan(raw)
    view.chk_log_y.setChecked(False)

    by_spin = {c.spin: c.symbol for c in view._current_curves}
    assert by_spin == {"uu": "o", "dd": "s", "ud": "t1", "du": "d"}
    plots = {item.name(): item for item in view.plot_widget.listDataItems()}
    assert plots["uu (OFF/OFF)"].opts["symbol"] == "o"
    assert plots["dd (ON/ON)"].opts["symbol"] == "s"
    assert plots["ud (OFF/ON)"].opts["symbol"] == "t1"
    assert plots["du (ON/OFF)"].opts["symbol"] == "d"

    # Changing each spin family's Symbol combo updates its rendered marker immediately
    for family, new_sym in (("u", "star"), ("d", "h"), ("ud", "+"), ("du", "x")):
        combo = view.spin_style_controls[family]["symbol"]
        combo.setCurrentIndex(combo.findData(new_sym))
    by_spin_custom = {c.spin: c.symbol for c in view._current_curves}
    assert by_spin_custom == {"uu": "star", "dd": "h", "ud": "+", "du": "x"}

    # Add a second scan (pre-reduced pySAred) and test both 'spin' and 'scan' symbol modes
    qz = np.linspace(0.01, 0.08, 6)
    red_channels = {
        ch: ReducedChannelData(
            channel=ch,
            source_path=f"006000_{ch}.dat",
            angle=qz,
            intensity=np.linspace(1.0, 0.1, 6),
            uncertainty=np.full(6, 0.01),
            angle_mode="Qz",
        )
        for ch in ("uu", "dd", "ud", "du")
    }
    red_scan = ScanData(
        file_path="006000_SFM.dat",
        metadata=ScanMetadata(run_number=6000, title="Reduced 4ch"),
        variables={
            "Qz": ScanVariable(0, "Qz", "Qz", "Å⁻¹", "", 0, True, qz),
            "Reflectivity": ScanVariable(1, "Reflectivity", "R", "", "", 0, False, np.linspace(1.0, 0.1, 6)),
        },
        is_reduced=True,
        reduced_info=ReducedScanInfo(base_name="006000", angle_mode="Qz", wavelength=5.21, channels=red_channels),
        display_name="006000",
    )
    view.add_scan(red_scan)
    red_curves_spin = {c.spin: c.symbol for c in view._current_curves if c.is_reduced}
    assert red_curves_spin == {"uu": "star", "dd": "h", "ud": "+", "du": "x"}

    # Switch to 'scan' mode -> each scan gets DATASET_SYMBOLS[palette_index], per-spin combos disabled
    view.combo_symbol_mode.setCurrentIndex(view.combo_symbol_mode.findData("scan"))
    for controls in view.spin_style_controls.values():
        assert not controls["symbol"].isEnabled()
    by_source = {}
    for c in view._current_curves:
        by_source.setdefault(c.source_path, set()).add(c.symbol)
    assert len(by_source) == 2
    # Each scan has a single uniform symbol across all its spin channels, and the 2 scans differ
    for syms in by_source.values():
        assert len(syms) == 1
    chosen_scan_syms = {next(iter(s)) for s in by_source.values()}
    assert chosen_scan_syms == {DATASET_SYMBOLS[0], DATASET_SYMBOLS[1]}

    # Switching back to 'spin' mode re-enables per-spin symbol pickers
    view.combo_symbol_mode.setCurrentIndex(view.combo_symbol_mode.findData("spin"))
    for controls in view.spin_style_controls.values():
        assert controls["symbol"].isEnabled()


def test_overlay_palette_changes_preserve_data_and_visibility_identity(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    for name in ("first.nxs", "second.nxs", "third.nxs"):
        data = scan(name)
        data.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
        view.add_scan(data)
    assert view.combo_down_colormap.currentText() == "Blues"
    assert view.combo_up_colormap.currentText() == "Reds"
    before = {c.source_path + c.label.split("]")[-1]: (c.color, c.y.copy(), c.y_lower.copy(), c.symbol) for c in view._current_curves}
    for c in view._current_curves:
        rgb = to_rgb(c.color)
        if "d (ON)" in c.label:
            assert rgb[2] > rgb[0]
            assert np.all(c.indices % 2 == 0)
        else:
            assert rgb[0] > rgb[2]
            assert np.all(c.indices % 2 == 1)
    view.set_overlay_keys(["second.nxs", "third.nxs"])
    for c in view._current_curves:
        original = before[c.source_path + c.label.split("]")[-1]]
        assert c.color == original[0]
        assert c.symbol == original[3]
    down_colors = [c.color for c in view._current_curves if "d (ON)" in c.label]
    view.combo_up_colormap.setCurrentText("Greens")
    assert [c.color for c in view._current_curves if "d (ON)" in c.label] == down_colors
    for c in view._current_curves:
        original = before[c.source_path + c.label.split("]")[-1]]
        np.testing.assert_array_equal(c.y, original[1])
        np.testing.assert_array_equal(c.y_lower, original[2])
        if "u (OFF)" in c.label:
            assert to_rgb(c.color)[1] > to_rgb(c.color)[0]
    view.combo_down_colormap.setCurrentText("Purples_r")
    assert "Purples_r" == view.combo_down_colormap.currentText()
