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


def test_pure_nr_and_combined_curves_follow_nr_colormap_and_styles(qtbot):
    """Unpolarized NR (constant Flipper1=0) and Combined mode must obey the NR style group."""
    view = ScanPlotView()
    qtbot.addWidget(view)

    # Pure NR raw scan where Nomad logs constant Flipper1 = 0
    nr_scan = scan("003526.nxs")
    nr_scan.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 0, 0]))
    nr_scan.variables["Flipper2"] = ScanVariable(4, "Flipper2", "F2", "", "", 0, False, np.array([0, 0, 0]))
    view.add_scan(nr_scan)
    view.chk_log_y.setChecked(False)

    assert not view.combo_spin.isEnabled()
    assert len(view._current_curves) == 1
    curve = view._current_curves[0]
    assert curve.spin is None
    assert curve.label == "NR (unpolarized)"
    mid = DEFAULT_SHADE_RANGE[0] + (DEFAULT_SHADE_RANGE[1] - DEFAULT_SHADE_RANGE[0]) * 0.5
    assert curve.color == to_hex(colormaps["viridis"](mid))

    # Changing NR colormap, shade range, symbol, line style, line width, and marker size updates plot
    nr_ctrl = view.spin_style_controls["nr"]
    nr_ctrl["colormap"].setCurrentText("plasma")
    assert view._current_curves[0].color == to_hex(colormaps["plasma"](mid))
    nr_ctrl["symbol"].setCurrentIndex(nr_ctrl["symbol"].findData("star"))
    nr_ctrl["line_style"].setCurrentIndex(nr_ctrl["line_style"].findData("dashed"))
    nr_ctrl["line_width"].setValue(3.5)
    nr_ctrl["marker_size"].setValue(9.0)
    item = view.plot_widget.listDataItems()[0]
    assert item.opts["symbol"] == "star"
    assert item.opts["pen"].style() == Qt.PenStyle.DashLine
    assert item.opts["pen"].widthF() == pytest.approx(3.5)
    assert item.opts["symbolSize"] == pytest.approx(9.0)

    # Polarized scan switched to Combined / Unpolarized (NR) mode also obeys NR colormap
    pol_scan = scan("005572.nxs")
    pol_scan.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
    view.clear_scans()
    view.add_scan(pol_scan)
    assert view.combo_spin.isEnabled()
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("all"))
    nr_ctrl["colormap"].setCurrentText("inferno")
    assert len(view._current_curves) == 1
    assert view._current_curves[0].color == to_hex(colormaps["inferno"](mid))


def test_waterfall_colormap_spans_checked_scans_and_updates_on_cmap_change(qtbot):
    """In waterfall mode, checking a subset of loaded scans must span the full colormap shade range."""
    view = ScanPlotView()
    qtbot.addWidget(view)

    # Load 10 pure NR scans (all constant Flipper1 = 0), matching a folder session
    paths = []
    for run in range(3520, 3530):
        path = f"{run:06d}.nxs"
        paths.append(path)
        sc = scan(path)
        sc.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 0, 0]))
        view.add_scan(sc, make_checked=False)

    # Check only 3 adjacent scans out of 10 and enable waterfall
    view.chk_waterfall.setChecked(True)
    view.set_overlay_keys(paths[:3])
    view._on_shade_range_changed(0.20, 0.80)

    # Even with a qualitative colormap like tab10, all 3 checked scans must have distinct colors
    view.combo_nr_colormap.setCurrentText("tab10")
    tab10_colors = [c.color for c in view._current_curves]
    assert len(tab10_colors) == 3
    assert len(set(tab10_colors)) == 3
    assert tab10_colors == [
        to_hex(colormaps["tab10"](0.20)),
        to_hex(colormaps["tab10"](0.50)),
        to_hex(colormaps["tab10"](0.80)),
    ]

    # Switching colormap immediately updates all 3 checked scans across [0.20, 0.80]
    view.combo_nr_colormap.setCurrentText("plasma")
    plasma_colors = [c.color for c in view._current_curves]
    assert plasma_colors == [
        to_hex(colormaps["plasma"](0.20)),
        to_hex(colormaps["plasma"](0.50)),
        to_hex(colormaps["plasma"](0.80)),
    ]
    assert plasma_colors != tab10_colors

    # Turning waterfall off reverts to loaded-session palette indexing
    view.chk_waterfall.setChecked(False)
    off_colors = [c.color for c in view._current_curves]
    assert off_colors == [
        to_hex(colormaps["plasma"](0.20 + 0.60 * i / 9))
        for i in range(3)
    ]
