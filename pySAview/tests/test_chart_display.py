import json
import re
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QHeaderView, QLabel, QPushButton, QSizePolicy, QWidget

from pySAview.core.models import ScanData, ScanMetadata, ScanVariable
from pySAview.ui.flow_layout import FlowContainer, configure_compact_combo, fit_combo_popup, refresh_combo_popups
from pySAview.ui.scan_plot_view import ScanPlotView
from pySAview.ui.theme import (
    DARK_THEME,
    LIGHT_THEME,
    SEMANTIC_COLORS_DARK,
    SEMANTIC_COLORS_LIGHT,
    build_theme,
    semantic_colors,
)
from pySAview.tests.test_processing_ui import scan


def _contrast_ratio(hex_a: str, hex_b: str) -> float:
    def _lum(hx: str) -> float:
        r, g, b = (int(hx[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    la, lb = _lum(hex_a), _lum(hex_b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_data_panel_collapse_keeps_data_and_expands_chart(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.resize(1200, 900)
    view.add_scan(scan())
    view.show()
    qtbot.wait(20)
    height = view.plot_widget.height()
    rows = view.curve_data_table.rowCount()
    view.chk_show_data_panel.setChecked(False)
    qtbot.wait(20)
    assert view.bottom_tabs.isHidden()
    assert view.plot_widget.height() > height
    assert view.curve_data_table.rowCount() == rows
    view.chk_show_data_panel.setChecked(True)
    assert not view.bottom_tabs.isHidden()


def test_axis_fonts_and_hidden_legend_survive_replot_and_theme(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan())
    view.spin_axis_font_size.setValue(18)
    view.chk_show_legend.setChecked(False)
    view.chk_log_y.setChecked(False)
    view.set_theme(True)
    assert not view.legend.isVisible()
    for name in ("left", "bottom"):
        axis = view.plot_widget.getAxis(name)
        assert axis.style["tickFont"].pointSizeF() == 18
        assert axis.labelStyle["font-size"] == "18pt"
    view.chk_show_legend.setChecked(True)
    assert view.legend.isVisible()


def test_axis_titles_keep_text_units_and_contrast(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan())
    original = {name: (view.plot_widget.getAxis(name).labelText,
                       view.plot_widget.getAxis(name).labelUnits)
                for name in ("left", "bottom")}
    for dark in (True, False, True):
        view.set_theme(dark)
        view.spin_axis_font_size.setValue(20 if dark else 12)
        view.chk_show_legend.setChecked(not dark)
        view.chk_show_data_panel.setChecked(not dark)
        view._update_plot()
        for name in ("left", "bottom"):
            axis = view.plot_widget.getAxis(name)
            assert axis.labelText
            assert (axis.labelText, axis.labelUnits) == original[name]
            assert axis.label.isVisible()
            assert axis.labelStyle["color"] == ("#f1f5f9" if dark else "#1e293b")
            assert axis.labelText in axis.label.toPlainText()


def test_theme_focus_disabled_contrast_and_spinbox_scaling():
    for name, qss in (("light", LIGHT_THEME), ("dark", DARK_THEME)):
        # No bare outline: none without replacement
        assert "outline: none" not in qss, f"Bare outline: none found in {name}"
        # Visible focus rings on all required controls, with valid QSS subcontrol ordering
        assert "QCheckBox:focus::indicator" not in qss, f"Invalid pseudo-state before subcontrol in {name}"
        for sel in (
            "QPushButton:focus",
            "QCheckBox:focus",
            "QCheckBox::indicator:focus",
            "QSlider:focus",
            "QTabBar::tab:focus",
            "QTreeWidget:focus",
            "QTableWidget:focus",
            "QListWidget:focus",
        ):
            assert sel in qss, f"Missing {sel} in {name}"
        # Clear disabled states
        for sel in (
            "QPushButton:disabled",
            "QComboBox:disabled",
            "QSpinBox:disabled",
            "QDoubleSpinBox:disabled",
            "QLineEdit:disabled",
            "QCheckBox:disabled",
        ):
            assert sel in qss, f"Missing {sel} in {name}"

    # Light mode unselected tab contrast >= 7:1 (#334155 on #e2e8f0)
    assert "color: #334155;" in LIGHT_THEME
    assert _contrast_ratio("#334155", "#e2e8f0") >= 7.0

    # WCAG 2.2 AA (>= 4.5:1) for all semantic text colors in both Light and Dark themes
    for role in ("title", "section-title", "accent", "info", "muted", "warning", "error", "success"):
        for bg in ("#ffffff", "#f8fafc", "#f1f5f9"):
            assert _contrast_ratio(SEMANTIC_COLORS_LIGHT[role], bg) >= 4.5, f"Light {role} on {bg}"
        for bg in ("#0b1120", "#0f172a", "#1e293b"):
            assert _contrast_ratio(SEMANTIC_COLORS_DARK[role], bg) >= 4.5, f"Dark {role} on {bg}"

    # Overillumination curve meets >= 3:1 graphical contrast (and >= 4.5:1!) on plot backgrounds
    assert SEMANTIC_COLORS_LIGHT["overillumination"] == "#b45309"
    assert _contrast_ratio(SEMANTIC_COLORS_LIGHT["overillumination"], "#ffffff") >= 3.0
    assert _contrast_ratio(SEMANTIC_COLORS_DARK["overillumination"], "#0b1120") >= 3.0

    # Dynamic spinbox button height & collision-free font-size scaling across 9..24px
    for is_dark in (False, True):
        for base in (9, 12, 13, 14, 18, 24):
            built = build_theme(is_dark, base)
            expected_title = max(10, base + 1)
            expected_small = max(8, base - 2)
            expected_spin_h = 14 if base == 13 else max(12, int(round(6 + 0.65 * base)))
            assert f"QWidget {{\n    font-family:" in built
            assert f"font-size: {base}px;" in built
            assert f"font-size: {expected_title}px;" in built
            assert f"font-size: {expected_small}px;" in built
            assert f"height: {expected_spin_h}px;" in built


def test_flow_layout_wraps_ignored_zero_min_width_and_refreshes_combo_popups(qtbot, qapp):
    host = FlowContainer(margin=0, h_spacing=6, v_spacing=4)
    qtbot.addWidget(host)
    for idx in range(4):
        btn = QPushButton(f"Tool {idx}")
        btn.setFixedWidth(70)
        host.addWidget(btn)
    coords = QLabel("Cursor: (X: 0.1234, Y: 5.678e-3)")
    coords.setMinimumWidth(0)
    coords.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    host.addWidget(coords)

    # Width leaves only ~10px after 4*70 + 3*6 = 298px -> coords MUST wrap to row 2 instead of collapsing to 0..10px!
    host.resize(310, 120)
    host.show()
    qapp.processEvents()
    first_btn = host.flow_layout.itemAt(0).widget()
    assert coords.y() >= first_btn.geometry().bottom()
    assert coords.width() >= 200

    # refresh_combo_popups recomputes popup min width after a live UI font increase
    prev_qss = qapp.styleSheet()
    try:
        box = QWidget()
        qtbot.addWidget(box)
        combo = configure_compact_combo(QComboBox(box), min_chars=8)
        combo.addItem("Long Reflectivity Channel Label (Counts / Monitor1)")
        qapp.setStyleSheet(build_theme(False, 11))
        fit_combo_popup(combo)
        small_w = combo.view().minimumWidth()

        qapp.setStyleSheet(build_theme(False, 22))
        refresh_combo_popups(box)
        large_w = combo.view().minimumWidth()
        assert large_w > small_w
    finally:
        qapp.setStyleSheet(prev_qss)


def test_scan_plot_view_a11y_table_shortcuts_and_font_scaling(qtbot, qapp):
    prev_qss = qapp.styleSheet()
    try:
        qapp.setStyleSheet(build_theme(False, 13))
        view = ScanPlotView()
        qtbot.addWidget(view)
        view.resize(1100, 800)
        data = scan()
        data.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
        view.add_scan(data)
        view.show()
        qapp.processEvents()

        # No hardcoded inline font-size anywhere on child labels/buttons in ScanPlotView
        for w in view.findChildren(QWidget):
            assert not re.search(r"font-size\s*:", w.styleSheet()), f"Hardcoded font-size on {type(w).__name__}: {w.styleSheet()}"

        # Title is not clipped to 44px max height
        assert view.lbl_title.maximumHeight() > 100

        # Live UI font scaling updates label pixel sizes cleanly
        qapp.setStyleSheet(build_theme(False, 22))
        view.set_theme(False)
        qapp.processEvents()
        view.lbl_title.ensurePolished()
        assert view.lbl_title.font().pixelSize() >= 22

        # Data table uses Interactive columns with horizontal scrollbar (not squished Stretch)
        hdr = view.curve_data_table.horizontalHeader()
        assert hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
        assert view.curve_data_table.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

        # All 4 spin-family groups have distinct accessible names on every control
        for ctrl_key in ("colormap", "preview", "symbol", "line_style", "line_width", "marker_size"):
            names = {view.spin_style_controls[sp][ctrl_key].accessibleName() for sp in ("d", "u", "ud", "du")}
            assert len(names) == 4 and all(names)

        # Light Mode overillumination curve uses darkened WCAG >= 3:1 amber (#b45309)
        view.chk_overillumination.setChecked(True)
        view.chk_show_overill_curve.setChecked(True)
        data.slit_defaults = (1.0, 1.0)
        view._update_plot()
        ovl_item = next(item for item in view.plot_widget.listDataItems() if "Overillumination" in (item.name() or ""))
        assert ovl_item.opts["pen"].color().name().lower() == semantic_colors(False)["overillumination"]
        view.set_theme(True)
        ovl_item_dark = next(item for item in view.plot_widget.listDataItems() if "Overillumination" in (item.name() or ""))
        assert ovl_item_dark.opts["pen"].color().name().lower() == semantic_colors(True)["overillumination"]

        # View-scoped keyboard shortcuts work when plot has focus, and are guarded when spinbox/combo has focus
        view.plot_widget.setFocus()
        qapp.processEvents()
        log_y_before = view.chk_log_y.isChecked()
        view._run_view_shortcut(view.chk_log_y.toggle)
        assert view.chk_log_y.isChecked() != log_y_before

        log_x_before = view.chk_log_x.isChecked()
        view._run_view_shortcut(view.chk_log_x.toggle)
        assert view.chk_log_x.isChecked() != log_x_before

        x_before = view.combo_x.currentData()
        view._run_view_shortcut(view._toggle_theta_q)
        assert view.combo_x.currentData() != x_before

        # Focused spinbox or combo blocks shortcut execution
        view.spin_wavelength.setVisible(True)
        view.spin_wavelength.setFocus()
        qapp.processEvents()
        log_y_locked = view.chk_log_y.isChecked()
        view._run_view_shortcut(view.chk_log_y.toggle)
        assert view.chk_log_y.isChecked() == log_y_locked

        view.combo_x.setFocus()
        qapp.processEvents()
        x_locked = view.combo_x.currentData()
        view._run_view_shortcut(view._toggle_theta_q)
        assert view.combo_x.currentData() == x_locked
    finally:
        qapp.setStyleSheet(prev_qss)


def test_scan_plot_view_session_state_roundtrip(qtbot):
    first = ScanPlotView()
    qtbot.addWidget(first)
    data = scan("session_scan.nxs")
    data.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
    first.add_scan(data)

    first.combo_x.setCurrentIndex(first.combo_x.findData("Q"))
    first.combo_y.setCurrentIndex(first.combo_y.findData("Detector1"))
    first.combo_norm.setCurrentIndex(first.combo_norm.findData("monitor_cps"))
    first.spin_reference_rate.setValue(2500.0)
    first.combo_sigma.setCurrentIndex(first.combo_sigma.findData(3))
    first.spin_wavelength.setValue(4.95)
    first.combo_spin.setCurrentIndex(first.combo_spin.findData("flipper1"))
    first.combo_style.setCurrentIndex(first.combo_style.findData("points"))
    first.chk_log_x.setChecked(True)
    first.chk_log_y.setChecked(False)
    first.chk_errors.setChecked(False)
    first.chk_show_legend.setChecked(False)
    first.chk_show_data_panel.setChecked(False)
    first.chk_waterfall.setChecked(True)
    first.combo_waterfall_mode.setCurrentIndex(first.combo_waterfall_mode.findData("linear"))
    first.spin_waterfall_spacing.setValue(2.5)
    first._on_shade_range_changed(0.25, 0.85)
    first.combo_symbol_mode.setCurrentIndex(first.combo_symbol_mode.findData("scan"))
    first.spin_style_controls["u"]["colormap"].setCurrentText("viridis")
    first.spin_style_controls["u"]["symbol"].setCurrentIndex(first.spin_style_controls["u"]["symbol"].findData("star"))
    first.spin_style_controls["u"]["line_style"].setCurrentIndex(first.spin_style_controls["u"]["line_style"].findData("dashed"))
    first.spin_style_controls["u"]["line_width"].setValue(3.5)
    first.spin_style_controls["u"]["marker_size"].setValue(8.0)

    state = first.get_session_state()
    # Must be strictly JSON-serializable with allow_nan=False
    serialized = json.dumps(state, allow_nan=False)
    reloaded = json.loads(serialized)

    second = ScanPlotView()
    qtbot.addWidget(second)
    second.add_scan(data)
    second.apply_session_state(reloaded)

    assert second.combo_x.currentData() == "Q"
    assert second.combo_y.currentData() == "Detector1"
    assert second.combo_norm.currentData() == "monitor_cps"

    # Legacy saved session using "monitor_time" migrates cleanly to "monitor_cps".
    legacy_state = dict(reloaded, normalization="monitor_time")
    third = ScanPlotView()
    qtbot.addWidget(third)
    third.add_scan(data)
    third.apply_session_state(legacy_state)
    assert third.combo_norm.currentData() == "monitor_cps"
    assert second.spin_reference_rate.value() == pytest.approx(2500.0)
    assert second.combo_sigma.currentData() == 3
    assert second.spin_wavelength.value() == pytest.approx(4.95)
    assert second.spin_red_wavelength.value() == pytest.approx(4.95)
    assert second.combo_spin.currentData() == "flipper1"
    assert second.combo_style.currentData() == "points"
    assert second.chk_log_x.isChecked() is True
    assert second.chk_log_y.isChecked() is False
    assert second.chk_errors.isChecked() is False
    assert second.chk_show_legend.isChecked() is False
    assert second.chk_show_data_panel.isChecked() is False
    assert second.bottom_tabs.isHidden()
    assert second.chk_waterfall.isChecked() is True
    assert second.combo_waterfall_mode.isEnabled()
    assert second.combo_waterfall_mode.currentData() == "linear"
    assert second.spin_waterfall_spacing.value() == pytest.approx(2.5)
    assert second.shade_range == pytest.approx((0.25, 0.85))
    assert second.combo_symbol_mode.currentData() == "scan"
    assert second.spin_style_controls["u"]["colormap"].currentText() == "viridis"
    assert second.spin_style_controls["u"]["symbol"].currentData() == "star"
    assert second.spin_style_controls["u"]["line_style"].currentData() == "dashed"
    assert second.spin_style_controls["u"]["line_width"].value() == pytest.approx(3.5)
    assert second.spin_style_controls["u"]["marker_size"].value() == pytest.approx(8.0)

    # Malformed / out-of-range session state is ignored cleanly without crashing
    second.apply_session_state({"shade_range": [-1, 9], "wavelength": -5, "spin_styles": "bad"})
    assert second.shade_range == pytest.approx((0.25, 0.85))
    assert second.spin_wavelength.value() == pytest.approx(4.95)


def test_unfocused_checkboxes_have_no_blue_box_in_both_themes(qtbot, qapp):
    """Regression: unfocused QCheckBox widgets must never draw a blue focus border."""
    from PyQt6.QtWidgets import QCheckBox, QPushButton, QVBoxLayout, QWidget

    prev_qss = qapp.styleSheet()
    try:
        for dark in (False, True):
            qapp.setStyleSheet(build_theme(dark, font_size_px=12))
            host = QWidget()
            qtbot.addWidget(host)
            lay = QVBoxLayout(host)
            btn = QPushButton("Other control")
            cb_unchecked = QCheckBox("Log X")
            cb_checked = QCheckBox("Log Y")
            cb_checked.setChecked(True)
            lay.addWidget(btn)
            lay.addWidget(cb_unchecked)
            lay.addWidget(cb_checked)
            host.resize(260, 140)
            host.show()
            btn.setFocus()
            qapp.processEvents()

            def _outer_blue_pixels(cb: QCheckBox) -> int:
                img = host.grab().toImage()
                r = cb.geometry()
                cnt = 0
                for x in range(r.left() + 30, r.right() + 1):
                    for y in (r.top(), r.top() + 1, r.bottom() - 1, r.bottom()):
                        col = img.pixelColor(x, y)
                        if col.blue() > 150 and col.red() < 80:
                            cnt += 1
                return cnt

            # Neither unchecked nor checked unfocused checkbox may have a blue box border
            assert _outer_blue_pixels(cb_unchecked) == 0
            assert _outer_blue_pixels(cb_checked) == 0

            # Focusing a checkbox shows the focus border only on the focused one
            cb_unchecked.setFocus()
            qapp.processEvents()
            assert _outer_blue_pixels(cb_unchecked) > 0
            assert _outer_blue_pixels(cb_checked) == 0
            host.close()
    finally:
        qapp.setStyleSheet(prev_qss)


def test_4channel_spin_filter_displays_all_channels_by_default_and_warns_when_hiding(qtbot):
    """4-channel raw scans display uu/ud/dd/du automatically and show a clear notice if a spin filter hides channels."""
    view = ScanPlotView()
    qtbot.addWidget(view)
    n = 12
    th = np.repeat(np.array([0.2, 0.5, 0.8]), 4)
    f1 = np.tile(np.array([1.0, 1.0, 0.0, 0.0]), 3)
    f2 = np.tile(np.array([1.0, 0.0, 0.0, 1.0]), 3)
    det = np.tile(np.array([400.0, 15.0, 380.0, 12.0]), 3)
    mon = np.full(n, 5000.0)
    data = ScanData(
        file_path="full_4ch.nxs",
        metadata=ScanMetadata(run_number="5790"),
        variables={
            "th": ScanVariable(0, "th", "th", "deg", "", 1, True, th),
            "Detector1": ScanVariable(1, "Detector1", "Det", "counts", "", 0, False, det),
            "Monitor1": ScanVariable(2, "Monitor1", "Mon", "counts", "", 0, False, mon),
            "Flipper1": ScanVariable(3, "Flipper1", "State1", "", "", 0, False, f1),
            "Flipper2": ScanVariable(4, "Flipper2", "State2", "", "", 0, False, f2),
        },
    )
    view.add_scan(data)
    assert view.combo_spin.currentData() == "split"
    assert [c.spin for c in view._current_curves] == ["uu", "ud", "dd", "du"]
    assert "Polarization filter active" not in view.lbl_processing.text()

    # Filtering to NSF hides ud/du and clearly announces the hidden channels
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("nsf"))
    assert [c.spin for c in view._current_curves] == ["uu", "dd"]
    assert "Polarization filter active" in view.lbl_processing.text()
    assert "ud" in view.lbl_processing.text() and "du" in view.lbl_processing.text()

    # Switching back to Split restores all 4 channels and clears the filter notice
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("split"))
    assert [c.spin for c in view._current_curves] == ["uu", "ud", "dd", "du"]
    assert "Polarization filter active" not in view.lbl_processing.text()


def test_display_toggles_skip_table_rebuild_and_collapsed_panel_defers_updates(qtbot, monkeypatch):
    """Display-only toggles skip _update_data_table; collapsed panel defers rebuilds until expand or property read."""
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan("first.nxs", detector=(0, 100, 200), monitor=(1000, 1000, 2000)))
    view.add_scan(scan("second.nxs", detector=(0, 150, 300), monitor=(1000, 1000, 2000)))
    assert view.curve_data_table.rowCount() == 6
    assert view._data_table_dirty is False

    table_calls: list[int] = []
    orig_update_table = view._update_data_table

    def _spy_update_table(curves, x_label, y_label):
        table_calls.append(len(curves))
        return orig_update_table(curves, x_label, y_label)

    monkeypatch.setattr(view, "_update_data_table", _spy_update_table)

    # Display-only toggles must NOT rebuild the data table
    view.chk_log_y.setChecked(not view.chk_log_y.isChecked())
    view.chk_log_y.setChecked(not view.chk_log_y.isChecked())
    view.chk_waterfall.setChecked(True)
    view.spin_waterfall_spacing.setValue(2.0)
    view.chk_waterfall.setChecked(False)
    view.chk_errors.setChecked(not view.chk_errors.isChecked())
    view.chk_errors.setChecked(not view.chk_errors.isChecked())
    assert table_calls == []

    # Collapsing data panel defers numerical table updates until expanded
    view.btn_toggle_data_panel.setChecked(False)
    view.combo_norm.setCurrentIndex(view.combo_norm.findData("monitor"))
    assert table_calls == []
    assert view._data_table_dirty is True

    view.combo_norm.setCurrentIndex(view.combo_norm.findData("time"))
    assert table_calls == []
    assert view._data_table_dirty is True

    view.btn_toggle_data_panel.setChecked(True)
    assert len(table_calls) == 1
    assert view._data_table_dirty is False
    # Row 1 of first.nxs: 100 counts / 10 s = 10 counts/s
    assert float(view._curve_data_table.item(1, 4).text()) == pytest.approx(10.0)

    # Accessing .curve_data_table while collapsed flushes pending updates on demand
    table_calls.clear()
    view.btn_toggle_data_panel.setChecked(False)
    view.combo_norm.setCurrentIndex(view.combo_norm.findData("monitor"))
    assert table_calls == []
    assert view._data_table_dirty is True

    table = view.curve_data_table
    assert table is view._curve_data_table
    assert len(table_calls) == 1
    assert view._data_table_dirty is False
    # Row 1 of first.nxs: 100 / 1000 = 0.1
    assert float(table.item(1, 4).text()) == pytest.approx(0.1)

    # Re-expanding after an on-demand flush does not trigger a duplicate rebuild
    view.btn_toggle_data_panel.setChecked(True)
    assert len(table_calls) == 1


def test_refresh_reduction_defers_while_hidden_and_flushes_on_show_event(qtbot, qapp, monkeypatch):
    """refresh_reduction(defer_if_hidden=True) defers plotting while hidden and flushes on showEvent."""
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan("deferred.nxs"))
    assert not view.isVisible()

    plot_calls: list[None] = []
    orig_update_plot = view._update_plot

    def _spy_update_plot():
        plot_calls.append(None)
        return orig_update_plot()

    monkeypatch.setattr(view, "_update_plot", _spy_update_plot)

    # Hidden + defer_if_hidden=True marks dirty without replotting
    view.refresh_reduction(defer_if_hidden=True)
    assert plot_calls == []
    assert view._plot_dirty is True

    # Showing the view triggers showEvent, flushing the deferred redraw once
    view.show()
    qapp.processEvents()
    assert view._plot_dirty is False
    assert len(plot_calls) == 1

    # While visible, defer_if_hidden=True replots immediately
    plot_calls.clear()
    view.refresh_reduction(defer_if_hidden=True)
    assert view._plot_dirty is False
    assert len(plot_calls) == 1

    # While hidden, defer_if_hidden=False still replots immediately (headless compatibility)
    view.hide()
    qapp.processEvents()
    plot_calls.clear()
    view.refresh_reduction(defer_if_hidden=True)
    assert plot_calls == []
    assert view._plot_dirty is True
    view.refresh_reduction(defer_if_hidden=False)
    assert len(plot_calls) == 1
    assert view._plot_dirty is False


def test_channel_style_filter_auto_and_manual_toggle(qtbot):
    """Chart Display Options shows only relevant channel style boxes in Auto mode and supports NR/2/4/All overrides."""
    view = ScanPlotView()
    qtbot.addWidget(view)

    def visible_groups() -> set[str]:
        return {k for k, g in view.spin_style_groups.items() if not g.isHidden()}

    # Default filter is 'auto'; with no scans loaded, all 5 groups are visible
    assert view.spin_style_filter_buttons["auto"].isChecked()
    assert visible_groups() == {"nr", "d", "u", "ud", "du"}

    # 1. Pure NR scan (constant Flipper1=0) -> only NR style group shown
    nr_scan = scan("003526.nxs")
    nr_scan.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 0, 0]))
    view.add_scan(nr_scan)
    assert visible_groups() == {"nr"}

    # 2. 2-channel PNR scan -> only d and u shown (NR, ud, du hidden)
    pnr_2ch = scan("005572.nxs")
    pnr_2ch.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
    view.clear_scans()
    view.add_scan(pnr_2ch)
    assert visible_groups() == {"d", "u"}

    # Switching spin filter to Combined / Unpolarized (NR) shows only NR; Down-only shows only d
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("all"))
    assert visible_groups() == {"nr"}
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("flipper0"))
    assert visible_groups() == {"d"}
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("split"))
    assert visible_groups() == {"d", "u"}

    # 3. Mixed overlay (NR + 2-channel PNR) -> shows union {'nr', 'd', 'u'}
    view.add_scan(nr_scan)
    assert visible_groups() == {"nr", "d", "u"}

    # 4. 4-channel PNR scan -> shows d, u, ud, du (NR hidden)
    pnr_4ch = scan("005790.nxs")
    n = 8
    pnr_4ch.variables["th"].data = np.linspace(0.2, 1.6, n)
    pnr_4ch.variables["Detector1"].data = np.linspace(100.0, 20.0, n)
    pnr_4ch.variables["Monitor1"].data = np.full(n, 1000.0)
    pnr_4ch.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([1, 1, 0, 0, 1, 1, 0, 0]))
    pnr_4ch.variables["Flipper2"] = ScanVariable(4, "Flipper2", "F2", "", "", 0, False, np.array([1, 0, 0, 1, 1, 0, 0, 1]))
    view.clear_scans()
    view.add_scan(pnr_4ch)
    assert visible_groups() == {"d", "u", "ud", "du"}

    # NSF-only and SF-only filters automatically narrow style boxes
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("nsf"))
    assert visible_groups() == {"d", "u"}
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("sf"))
    assert visible_groups() == {"ud", "du"}
    view.combo_spin.setCurrentIndex(view.combo_spin.findData("split"))
    assert visible_groups() == {"d", "u", "ud", "du"}

    # 5. Manual overrides (NR | 2 | 4 | All | Auto) do not alter plotted curves or lose saved settings
    curves_before = [(c.spin, c.color, c.y.copy()) for c in view._current_curves]
    view.spin_style_controls["ud"]["colormap"].setCurrentText("Oranges")

    view.spin_style_filter_buttons["nr"].click()
    assert visible_groups() == {"nr"}
    view.spin_style_filter_buttons["2ch"].click()
    assert visible_groups() == {"d", "u"}
    view.spin_style_filter_buttons["4ch"].click()
    assert visible_groups() == {"d", "u", "ud", "du"}
    view.spin_style_filter_buttons["all"].click()
    assert visible_groups() == {"nr", "d", "u", "ud", "du"}
    assert view.spin_style_controls["ud"]["colormap"].currentText() == "Oranges"

    # Session state round-trip preserves channel_style_filter
    state = view.get_session_state()
    assert state["channel_style_filter"] == "all"
    view2 = ScanPlotView()
    qtbot.addWidget(view2)
    view2.add_scan(nr_scan)
    view2.apply_session_state(state)
    assert view2.spin_style_filter_buttons["all"].isChecked()
    assert {k for k, g in view2.spin_style_groups.items() if not g.isHidden()} == {"nr", "d", "u", "ud", "du"}

    # Returning to Auto restores active-channel filtering without mutating plotted curves
    view.spin_style_filter_buttons["auto"].click()
    assert visible_groups() == {"d", "u", "ud", "du"}
    assert len(view._current_curves) == len(curves_before)
    for c, (spin, _col, y_orig) in zip(view._current_curves, curves_before):
        assert c.spin == spin
        np.testing.assert_array_equal(c.y, y_orig)

    # Light & dark theme updates keep zero inline font-size on filter buttons
    for dark in (False, True):
        view.set_theme(dark)
        for btn in view.spin_style_filter_buttons.values():
            assert btn.accessibleName()
            assert not re.search(r"font-size\s*:", btn.styleSheet())


def test_legend_font_size_and_parameter_selection_always_keep_spin_state(qtbot):
    """Legend font size and parameter choice (subtitle, env sensor, motor) always preserve spin state."""
    from pySAview.core.models import MotorInfo, ScanMetadata

    view = ScanPlotView()
    qtbot.addWidget(view)

    s1 = scan("005572.nxs")
    s1.metadata = ScanMetadata(
        run_number=5572,
        title="Cryo Sweep",
        subtitle="10 K 0.5 T",
        environment_variables={"LakeshoreMain/LS_temperature": 10.2},
    )
    s1.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 1, 0]))
    s1.motors = {"pol_tr": MotorInfo("pol_tr", 128.0, 128.0, 0.0, "mm")}

    s2 = scan("003526.nxs")
    s2.metadata = ScanMetadata(
        run_number=3526,
        title="Room Temp NR",
        subtitle="ID_290826-1 on glass",
        environment_variables={"LakeshoreMain/LS_temperature": 295.4},
    )
    s2.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.array([0, 0, 0]))
    s2.motors = {"pol_tr": MotorInfo("pol_tr", 162.75, 162.75, 0.0, "mm")}

    view.add_scan(s1)
    view.add_scan(s2)
    y_before = [c.y.copy() for c in view._current_curves]

    # Legend font size updates LegendItem immediately
    view.spin_legend_font_size.setValue(16)
    assert view.legend.opts["labelTextSize"] == "16pt"

    def legend_names() -> list[str]:
        return [lbl.text for _sample, lbl in view.legend.items]

    # Default 'run' keeps run numbers + spin state
    default_names = legend_names()
    assert any("#5572" in n and "u (OFF)" in n for n in default_names)
    assert any("#5572" in n and "d (ON)" in n for n in default_names)
    assert any("#3526" in n and "NR (unpolarized)" in n for n in default_names)

    # Subtitle parameter always retains spin state
    view.combo_legend_param.setCurrentIndex(view.combo_legend_param.findData("subtitle"))
    sub_names = legend_names()
    assert "[10 K 0.5 T] u (OFF)" in sub_names
    assert "[10 K 0.5 T] d (ON)" in sub_names
    assert "[ID_290826-1 on glass] NR (unpolarized)" in sub_names

    # Environment sensor (temperature) always retains spin state
    env_idx = view.combo_legend_param.findData("env:LakeshoreMain/LS_temperature")
    assert env_idx >= 0
    view.combo_legend_param.setCurrentIndex(env_idx)
    env_names = legend_names()
    assert "[LS_temperature=10.2] u (OFF)" in env_names
    assert "[LS_temperature=10.2] d (ON)" in env_names
    assert "[LS_temperature=295.4] NR (unpolarized)" in env_names

    # Motor value (with units) always retains spin state
    mot_idx = view.combo_legend_param.findData("motor:pol_tr")
    assert mot_idx >= 0
    view.combo_legend_param.setCurrentIndex(mot_idx)
    mot_names = legend_names()
    assert "[pol_tr=128 mm] u (OFF)" in mot_names
    assert "[pol_tr=128 mm] d (ON)" in mot_names
    assert "[pol_tr=162.8 mm] NR (unpolarized)" in mot_names

    # Data values are completely unchanged by legend display customization
    for c, orig_y in zip(view._current_curves, y_before):
        np.testing.assert_array_equal(c.y, orig_y)

    # Hiding legend disables legend font size and parameter selector
    view.chk_show_legend.setChecked(False)
    assert not view.spin_legend_font_size.isEnabled()
    assert not view.combo_legend_param.isEnabled()
    view.chk_show_legend.setChecked(True)
    assert view.spin_legend_font_size.isEnabled()
    assert view.combo_legend_param.isEnabled()

    # Session state round-trip preserves legend font size and motor parameter
    state = view.get_session_state()
    assert state["legend_font_size"] == pytest.approx(16.0)
    assert state["legend_param"] == "motor:pol_tr"
    view2 = ScanPlotView()
    qtbot.addWidget(view2)
    view2.add_scan(s1)
    view2.add_scan(s2)
    view2.apply_session_state(state)
    assert view2.spin_legend_font_size.value() == pytest.approx(16.0)
    assert view2.combo_legend_param.currentData() == "motor:pol_tr"
    assert view2.legend.opts["labelTextSize"] == "16pt"
