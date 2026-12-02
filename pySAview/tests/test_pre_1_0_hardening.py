"""Pre-1.0 hardening regression tests covering rendering, I/O safety, reduction, Batch Export, and MainWindow."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from pySAview.core.export_tables import reflectivity_table, write_pysared_dat, write_pysared_summary
from pySAview.core.metadata_comparison import MISSING, build_metadata_comparison
from pySAview.core.models import MotorInfo, ScanData, ScanMetadata, ScanVariable
from pySAview.core.scan_calculations import PlottedCurve
from pySAview.core.off_specular import compute_off_specular_map
from pySAview.core.pysared_reader import (
    find_companion_summary,
    load_pysared_scan,
    merge_reduced_scans,
    parse_pysared_summary,
)
from pySAview.core.reduction.curvature import apply_curvature_by_spin
from pySAview.core.reduction.normalization import normalize_map
from pySAview.core.reduction.plateau import estimate_plateau_scale
from pySAview.core.reduction.polarization import (
    describe_scan_polarization,
    pair_spin_frames,
    select_frames,
)
from pySAview.core.reduction.resolution import compute_resolution_pysared
from pySAview.core.reduction.roi_extraction import find_reflection_peak_center
from pySAview.core.source_safety import validate_output_path
from pySAview.core.waterfall import waterfall_order
from pySAview.ui.batch_export_dialog import (
    BatchExportConfig,
    _wait_offspec_ready,
    execute_batch_export,
    plan_batch_export_paths,
)
from pySAview.ui.colormap_range import ColormapRange
from pySAview.ui.main_window import MainWindow
from pySAview.ui.plot_tools import format_scientific_tick, save_plot_image
from pySAview.ui.scan_plot_view import ScanPlotView


def _make_scan(
    path: str,
    *,
    run_number: int | None = 1001,
    subtitle: str = "Sample A",
    n_pts: int = 12,
    f1: np.ndarray | None = None,
    f2: np.ndarray | None = None,
    written: np.ndarray | None = None,
    th: np.ndarray | None = None,
    counts: np.ndarray | None = None,
) -> ScanData:
    th_arr = np.linspace(0.2, 2.0, n_pts) if th is None else np.asarray(th, dtype=float)
    n = len(th_arr)
    y_arr = np.full(n, 500.0, dtype=float) if counts is None else np.asarray(counts, dtype=float)
    variables: dict[str, ScanVariable] = {
        "th": ScanVariable(0, "th", "Incident angle", "deg", "angle", 1, True, th_arr),
        "tth": ScanVariable(1, "tth", "Detector angle", "deg", "angle", 0, False, 2.0 * th_arr),
        "ROI_Counts": ScanVariable(2, "ROI_Counts", "User ROI", "counts", "counts", 0, False, y_arr),
        "Monitor1": ScanVariable(3, "Monitor1", "Monitor", "counts", "counts", 0, False, np.full(n, 1000.0)),
        "Count": ScanVariable(4, "Count", "Time", "s", "Time", 0, False, np.full(n, 10.0)),
    }
    if f1 is not None:
        variables["Flipper1"] = ScanVariable(5, "Flipper1", "Flipper1", "", "pol", 0, False, np.asarray(f1, dtype=float))
    if f2 is not None:
        variables["Flipper2"] = ScanVariable(6, "Flipper2", "Flipper2", "", "pol", 0, False, np.asarray(f2, dtype=float))
    return ScanData(
        file_path=path,
        metadata=ScanMetadata(run_number=run_number, title="Title", subtitle=subtitle),
        variables=variables,
        motors={},
        written_frames=written,
    )


# ---------------------------------------------------------------------------
# 1. PyQtGraph Rendering, Legend & Plot Tools
# ---------------------------------------------------------------------------


def test_dark_mode_light_background_export_restyles_legend_and_restores(qtbot, tmp_path: Path):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.resize(700, 500)
    view.show()
    view.set_theme(True)
    scan = _make_scan("005572.nxs", f1=np.array([0, 1] * 6, dtype=float))
    view.add_scan(scan, make_checked=True, make_active=True)

    legend = view.plot_widget.plotItem.legend
    assert legend is not None and len(legend.items) >= 2
    before_html = [lbl.item.toHtml().lower() for _s, lbl in legend.items]
    assert all("#f1f5f9" in h for h in before_html)

    # Capture legend HTML while export temporarily switches dark -> light
    seen_during_export: list[str] = []
    orig_apply = save_plot_image

    from pySAview.ui.theme import apply_plot_theme

    apply_plot_theme(view.plot_widget, is_dark=False)
    for _s, lbl in legend.items:
        seen_during_export.append(lbl.item.toHtml().lower())
    assert all("#0f172a" in h for h in seen_during_export)
    assert all("#f1f5f9" not in h for h in seen_during_export)

    # Restore to dark and run full light_background=True PNG export
    apply_plot_theme(view.plot_widget, is_dark=True)
    out_png = tmp_path / "dark_to_light.png"
    orig_apply(view.plot_widget.plotItem, out_png, light_background=True)
    assert out_png.is_file() and out_png.stat().st_size > 0
    # After export completes, dark mode legend text is restored
    after_html = [lbl.item.toHtml().lower() for _s, lbl in legend.items]
    assert all("#f1f5f9" in h for h in after_html)


def test_dark_mode_light_background_export_restyles_embedded_colorbar(qtbot, tmp_path: Path):
    from pySAview.ui.detector_view import DetectorView
    from pySAview.ui.theme import apply_plot_theme

    det = DetectorView()
    qtbot.addWidget(det)
    det.resize(700, 500)
    det.show()
    det.set_theme(True)
    assert det.colorbar.axis.textPen().color().name().lower() == "#94a3b8"

    apply_plot_theme(det.plot_2d, is_dark=False)
    assert det.colorbar.axis.textPen().color().name().lower() == "#64748b"

    apply_plot_theme(det.plot_2d, is_dark=True)
    out_png = tmp_path / "det_light.png"
    save_plot_image(det.plot_2d.getPlotItem(), out_png, light_background=True)
    assert out_png.is_file() and out_png.stat().st_size > 0
    assert det.colorbar.axis.textPen().color().name().lower() == "#94a3b8"


def test_live_legend_font_size_updates_rendered_label_html(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    scan = _make_scan("005572.nxs", f1=np.array([0, 1] * 6, dtype=float))
    view.add_scan(scan, make_checked=True, make_active=True)
    legend = view.plot_widget.plotItem.legend
    assert legend is not None and len(legend.items) >= 2

    view.spin_legend_font_size.setValue(18)
    for _sample, lbl in legend.items:
        assert "18pt" in lbl.item.toHtml()


def test_legend_escapes_html_angle_brackets_and_preserves_spin_state(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    scan = _make_scan(
        "005572.nxs",
        subtitle="T < 10 K & Fe<100>",
        f1=np.array([0, 1] * 6, dtype=float),
    )
    view.add_scan(scan, make_checked=True, make_active=True)
    idx = view.combo_legend_param.findData("subtitle")
    assert idx >= 0
    view.combo_legend_param.setCurrentIndex(idx)

    legend = view.plot_widget.plotItem.legend
    assert legend is not None and len(legend.items) == 2
    plain_texts = [lbl.item.toPlainText() for _s, lbl in legend.items]
    assert any("T < 10 K & Fe<100>" in t and "d (ON)" in t for t in plain_texts)
    assert any("T < 10 K & Fe<100>" in t and "u (OFF)" in t for t in plain_texts)


def test_save_plot_image_raises_on_unwritable_png_path(qtbot, tmp_path: Path):
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.resize(400, 300)
    missing_dir_png = tmp_path / "does_not_exist" / "plot.png"
    with pytest.raises(OSError):
        save_plot_image(view.plot_widget.plotItem, missing_dir_png)


def test_format_scientific_tick_guards_extreme_log_exponent():
    assert format_scientific_tick(350.5, is_log_exponent=True) == ""
    assert format_scientific_tick(-350.5, is_log_exponent=True) == ""
    assert format_scientific_tick(-3.0, is_log_exponent=True) == "10⁻³"


# ---------------------------------------------------------------------------
# 2. Core Safety, Exports, Polarization, Reduction & Metadata Comparison
# ---------------------------------------------------------------------------


def test_write_pysared_dat_deduplicates_colliding_stems_and_handles_all_nan_resolution(tmp_path: Path):
    c1 = PlottedCurve(
        label="u (OFF)",
        x=np.array([0.01, 0.02, 0.03]),
        y=np.array([1.0, 0.5, 0.2]),
        y_err=np.array([0.05, 0.04, 0.03]),
        color="#ff0000",
        indices=np.arange(3),
        spin="u",
        source_path=str(tmp_path / "dirA" / "005790.nxs"),
        wavelength=5.21,
        resolution=np.array([np.nan, np.nan, np.nan]),
    )
    c2 = PlottedCurve(
        label="u (OFF)",
        x=np.array([0.01, 0.02, 0.03]),
        y=np.array([0.9, 0.4, 0.1]),
        y_err=np.array([0.05, 0.04, 0.03]),
        color="#ff0000",
        indices=np.arange(3),
        spin="u",
        source_path=str(tmp_path / "dirB" / "005790.nxs"),
        wavelength=5.21,
        resolution=None,
    )
    records: list[dict] = []
    written = write_pysared_dat(
        tmp_path / "out.dat",
        [c1, c2],
        include_resolution=True,
        scan_records=records,
    )
    assert len(written) == 2
    paths = [p for p, _ in written]
    assert len({str(p).lower() for p in paths}) == 2
    assert written[0][1] == 3  # all-NaN resolution fell back to 3-column output instead of dropping all points!
    assert len(records) == 2
    assert records[0]["scan_stem"].lower() != records[1]["scan_stem"].lower()


def test_core_exporters_auto_protect_implicit_source_paths(tmp_path: Path):
    src_dat = tmp_path / "source.dat"
    src_dat.write_text("0.01 1.0 0.1\n", encoding="utf-8")
    curve = PlottedCurve(
        label="NR",
        x=np.array([0.01]),
        y=np.array([1.0]),
        y_err=np.array([0.1]),
        color="#000000",
        indices=np.arange(1),
        spin=None,
        source_path=str(src_dat),
    )
    with pytest.raises(ValueError):
        write_pysared_dat(src_dat, [curve])

    src_summary = tmp_path / "005560_SFM_Data_reduction_summary.txt"
    src_summary.write_text("pySAred Data reduction Summary\n", encoding="utf-8")
    with pytest.raises(ValueError):
        write_pysared_summary(
            src_summary,
            input_file=str(src_summary),
            output_files=[],
            components=[],
        )

    with pytest.raises(ValueError):
        reflectivity_table([], "X", "Y", "status", [])


def test_find_companion_summary_respects_output_files_and_bom(tmp_path: Path):
    dat_db1 = tmp_path / "005560_uu (DB1) SFM.dat"
    dat_db2 = tmp_path / "005560_uu (DB2) SFM.dat"
    dat_db1.write_text("0.01 1.0 0.1\n0.02 0.8 0.1\n", encoding="utf-8")
    dat_db2.write_text("0.01 0.9 0.1\n0.02 0.7 0.1\n", encoding="utf-8")

    # Summary with UTF-8 BOM explicitly listing DB1 only
    summary_path = tmp_path / "005560_SFM_Data_reduction_summary.txt"
    summary_path.write_text(
        "\ufeffpySAred Data reduction Summary\n"
        "Output data files:\n"
        f"  {dat_db1.name}\n\n"
        "Instrument and export values:\n"
        "  Wavelength: 5.21\n"
        "  Export angle: Degrees\n",
        encoding="utf-8",
    )
    parsed_sum = parse_pysared_summary(summary_path)
    assert parsed_sum.export_angle == "Degrees"
    assert find_companion_summary(dat_db1) == summary_path.resolve()
    assert find_companion_summary(dat_db2) is None


def test_merge_reduced_scans_reconciles_angle_mode_and_wavelength(tmp_path: Path):
    # Channel 1 loaded without summary -> defaults to Qz
    dat_uu = tmp_path / "009999_uu (DB1) SFM.dat"
    dat_dd = tmp_path / "009999_dd (DB1) SFM.dat"
    dat_uu.write_text("0.5 1.0 0.05\n1.0 0.5 0.03\n", encoding="utf-8")
    dat_dd.write_text("0.5 0.9 0.05\n1.0 0.4 0.03\n", encoding="utf-8")
    scan_uu = load_pysared_scan([dat_uu])

    # Summary arrives with Degrees and wavelength 5.0 Å
    sum_path = tmp_path / "009999_SFM_Data_reduction_summary.txt"
    sum_path.write_text(
        "pySAred Data reduction Summary\n"
        "Output data files:\n"
        f"  {dat_dd.name}\n\n"
        "Instrument and export values:\n"
        "  Wavelength: 5.0\n"
        "  Export angle: Degrees\n",
        encoding="utf-8",
    )
    scan_dd = load_pysared_scan([dat_dd], summary_path=sum_path)
    merged = merge_reduced_scans(scan_uu, scan_dd)
    assert merged.reduced_info is not None
    ch_uu = merged.reduced_info.channels["uu"]
    ch_dd = merged.reduced_info.channels["dd"]
    assert ch_uu.angle_mode == "Degrees"
    np.testing.assert_allclose(ch_uu.theta_deg, [0.5, 1.0])
    np.testing.assert_allclose(ch_uu.qz, ch_dd.qz)


def test_aborted_2ch_scan_with_constant_flipper2_on_written_frames():
    # Written frames (0..3): Flipper1 switches 0/1, Flipper2 is constant 1.
    # Unwritten frames (4..5): pre-allocated zeros make raw Flipper2 look like {0, 1}!
    f1 = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    f2 = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    th = np.array([0.2, 0.2, 0.4, 0.4, 0.6, 0.6])
    tth = 2.0 * th
    written = np.array([True, True, True, True, False, False])

    downs = select_frames(6, f1, "down", written=written, flipper2=f2)
    assert downs.tolist() == [1, 3]
    ups, pair_downs = pair_spin_frames(th, tth, f1, written=written, flipper2=f2)
    assert ups.tolist() == [0, 2]
    assert pair_downs.tolist() == [1, 3]


def test_core_edge_cases_waterfall_metadata_offspec_reduction():
    # Waterfall ordering for _psd_uu, _u_off, _d_on, .h5/.hdf5
    ordered = waterfall_order(["005594_psd_uu.dat", "005572.h5", "005580_u_off.dat", "005560.hdf5"])
    assert ordered == ["005560.hdf5", "005572.h5", "005580_u_off.dat", "005594_psd_uu.dat"]

    # describe_scan_polarization tolerates string motor values
    s_str = _make_scan("a.nxs")
    s_str.motors["pol_tr"] = MotorInfo("pol_tr", "IN", None, None, "mm")
    assert "NR" in describe_scan_polarization(s_str)

    # Metadata comparison: duplicate filenames in different folders, NaN fields, all-unwritten frames
    s1 = _make_scan("dirA/005790.nxs", run_number=5790, written=np.zeros(12, dtype=bool))
    s1.metadata.duration = float("nan")
    s1.metadata.preset = float("nan")
    s1.metadata.reactor_power = float("nan")
    s2 = _make_scan("dirB/005790.nxs", run_number=5790)
    table = build_metadata_comparison([s1, s2])
    assert len(set(table.scan_headers)) == 2
    for row in table.rows:
        assert "nan" not in " ".join(row.values).lower()
    th_row = next(r for r in table.rows if r.parameter == "th range (°)")
    assert th_row.values[0] == MISSING

    # Zero-frame 2D detector map
    empty_map = compute_off_specular_map(np.zeros((0, 8, 8), dtype=float))
    assert empty_map.n_frames == 0
    assert empty_map.y_bounds == (0, 0)
    assert empty_map.y_varies is False

    # Short written/flipper in apply_curvature_by_spin
    warped = apply_curvature_by_spin(
        np.ones((6, 16), dtype=float),
        flipper=np.array([0.0, 1.0, 0.0]),
        written=np.array([True, True, True]),
        curvature_rad=0.01,
        roi_x_bounds=(4, 12),
    )
    assert warped.shape == (6, 16)

    # Invalid slits in compute_resolution_pysared produce NaN
    res = compute_resolution_pysared(
        np.array([0.5, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]),
        wavelength_angstrom=5.21, wavelength_resolution=0.005,
        distance_s1_mm=2000.0, distance_s2_mm=500.0,
    )
    assert np.isnan(res[0]) and np.isfinite(res[1])

    # NaN-safe peak finder
    prof = np.full(32, np.nan)
    assert find_reflection_peak_center(prof, prev_center=15.0) == 15.0

    # Extreme slope in plateau estimator stays finite
    est = estimate_plateau_scale(
        np.array([0.0100, 0.0101, 0.0102, 0.0103]),
        np.array([1.0, 1e8, 1e16, 1e24]),
    )
    assert np.isfinite(est.scale_factor) and "inf" not in est.note.lower()

    # Short monitor_variance raises ValueError in normalize_map
    with pytest.raises(ValueError):
        normalize_map(
            np.ones((4, 8)), np.arange(4), "monitor",
            monitor=np.ones(4) * 100.0, monitor_variance=np.ones(2),
        )


# ---------------------------------------------------------------------------
# 3. Scan Charts: Auto Plateau, Scale Factor Range, BKG ROI Lazy Default
# ---------------------------------------------------------------------------


def test_auto_plateau_respects_written_descending_and_4ch_nsf_only(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    # 4-channel scan stored in DESCENDING theta order, with an unwritten bad frame and weak SF channels
    n_q = 6
    th_desc = np.repeat(np.linspace(1.2, 0.15, n_q), 4)
    f1 = np.tile([1.0, 1.0, 0.0, 0.0], n_q)
    f2 = np.tile([1.0, 0.0, 0.0, 1.0], n_q)
    # NSF (uu, dd) plateau at 1000 counts/monitor; SF (ud, du) at 1 count/monitor
    counts = np.where(f1 == f2, 1_000_000.0, 1_000.0)
    # Append 2 unwritten junk frames with huge counts
    th_all = np.concatenate([th_desc, [0.05, 0.05]])
    f1_all = np.concatenate([f1, [1.0, 0.0]])
    f2_all = np.concatenate([f2, [1.0, 0.0]])
    counts_all = np.concatenate([counts, [1e10, 1e10]])
    written = np.array([True] * len(th_desc) + [False, False])

    scan = _make_scan("009001.nxs", th=th_all, counts=counts_all, f1=f1_all, f2=f2_all, written=written)
    view.add_scan(scan, make_checked=True, make_active=True)
    # Switch combo_spin to "all" — 4-ch plateau must still use NSF (uu, dd) only!
    idx_all = view.combo_spin.findData("all")
    view.combo_spin.setCurrentIndex(idx_all)
    idx_mon = view.combo_norm.findData("monitor")
    view.combo_norm.setCurrentIndex(idx_mon)

    view._on_auto_plateau_scale()
    assert scan.reduction_params.use_scale_factor is True
    assert scan.reduction_params.scale_factor == pytest.approx(1000.0, rel=0.05)

    # Small scale factor precision (1e-9) is no longer clamped to 1e-6
    view.spin_scale_factor.setValue(1e-9)
    assert view.spin_scale_factor.value() == pytest.approx(1e-9)


def test_effective_roi_does_not_freeze_bkg_bounds_when_bkg_disabled(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    scan = _make_scan("005572.nxs")
    scan.has_detector_2d = True
    scan.detector_shape = (12, 1024, 1024)
    scan.detector_roi = (350.0, 380.0, 280.0, 740.0)
    scan.reduction_params.subtract_background = False
    scan.reduction_params.bkg_roi_bounds = None
    scan.reduction_params.bkg_x_bounds = None

    view._effective_roi_and_bkg_counts(scan, "ROI_Counts")
    assert scan.reduction_params.bkg_roi_bounds is None
    assert scan.reduction_params.bkg_x_bounds is None


# ---------------------------------------------------------------------------
# 4. Batch Export Hardening
# ---------------------------------------------------------------------------


def test_batch_export_plan_spin_mode_state_restore_and_fast_offspec_fail(qtbot, tmp_path: Path):
    win = MainWindow()
    qtbot.addWidget(win)
    s_pnr = _make_scan(str(tmp_path / "005572.nxs"), run_number=5572, f1=np.array([0, 1] * 6, dtype=float))
    win.loaded_scans[s_pnr.file_path] = s_pnr
    win.view_charts.add_scan(s_pnr, make_checked=True, make_active=True)

    # 1. Filtered spin_mode changes planned pySAred .dat filenames
    cfg = BatchExportConfig(
        output_dir=tmp_path / "exports",
        selected_keys=[s_pnr.file_path],
        export_pysared_dat=True,
        export_reflectivity_tsv=False,
        export_chart_image=True,
        chart_combined=False,
        chart_per_scan=True,
    )
    planned_up = plan_batch_export_paths(cfg, win.loaded_scans, spin_mode="flipper1")
    names_up = {p.name for p in planned_up}
    assert "005572_uu () SFM.dat" in names_up
    assert "005572_dd () SFM.dat" not in names_up

    # 2. Batch export preserves _has_explicit_overlay_keys=False, chk_log_y, and _session_dirty=False
    win.view_charts._has_explicit_overlay_keys = False
    win.view_charts.chk_waterfall.setChecked(True)
    win.view_charts.chk_log_y.setChecked(True)
    win._session_dirty = False

    res = execute_batch_export(
        cfg,
        view_charts=win.view_charts,
        loaded_scans=win.loaded_scans,
        source_paths=[],
    )
    assert not res.errors
    assert win.view_charts._has_explicit_overlay_keys is False
    assert win.view_charts.chk_waterfall.isChecked() is True
    assert win.view_charts.chk_log_y.isChecked() is True
    assert win._session_dirty is False
    assert len(win.view_charts._current_curves) > 0

    # 3. _wait_offspec_ready exits immediately (not 30s) when no job is running and map is empty
    t0 = time.monotonic()
    ready, reason = _wait_offspec_ready(win.view_offspec, timeout_s=10.0)
    elapsed = time.monotonic() - t0
    assert ready is False
    assert elapsed < 1.0
    assert "Timed out" not in reason


# ---------------------------------------------------------------------------
# 5. MainWindow Shortcuts, WelcomeView Guard, Dialogs & ColormapRange Tab
# ---------------------------------------------------------------------------


def test_main_window_shortcuts_welcome_guards_and_dialog_theming(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)

    # Explicit Ctrl+Q and Ctrl+W on Windows + Ctrl+Shift+B (no AltGr+E collision)
    exit_keys = [k.toString() for k in win.act_exit.shortcuts()]
    close_keys = [k.toString() for k in win.act_unload_file.shortcuts()]
    assert QKeySequence("Ctrl+Q").toString() in exit_keys
    assert QKeySequence("Ctrl+W").toString() in close_keys
    assert win.act_batch_export.shortcut().toString() == QKeySequence("Ctrl+Shift+B").toString()

    # Tab switching shortcuts are no-ops while WelcomeView is active (no scans loaded)
    initial_idx = win.tabs.currentIndex()
    win._select_top_level_tab(3)
    assert win.tabs.currentIndex() == initial_idx
    win._cycle_top_level_tab(1)
    assert win.tabs.currentIndex() == initial_idx

    # Non-modal Quick Guide & Shortcuts dialogs restyle on Dark Mode toggle
    qg = win.show_quick_guide()
    sd = win.show_shortcuts_dialog()
    assert qg._is_dark is False and sd._is_dark is False
    win.act_dark_mode.setChecked(True)
    assert qg._is_dark is True and sd._is_dark is True
    assert "#0f172a" in qg.browser.toHtml().lower()

    # _clear_workspace resets combo_active_file and window title
    win.combo_active_file.addItem("Stale", "stale.nxs")
    win.setWindowTitle("Stale Title")
    win._clear_workspace()
    assert win.combo_active_file.count() == 0
    assert win.windowTitle() == "pySAview"


def test_colormap_range_real_tab_steps_between_handles_before_leaving(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    layout = QHBoxLayout(host)
    cr = ColormapRange()
    nxt = QPushButton("Next")
    layout.addWidget(cr)
    layout.addWidget(nxt)
    host.show()
    host.activateWindow()
    qtbot.waitExposed(host)

    cr.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.wait(0)
    assert host.focusWidget() is cr
    assert cr._active_handle == "low"

    # First Tab switches low -> high and keeps focus on ColormapRange
    qtbot.keyClick(cr, Qt.Key.Key_Tab)
    assert host.focusWidget() is cr
    assert cr._active_handle == "high"

    # Second Tab moves focus out to sibling button
    qtbot.keyClick(cr, Qt.Key.Key_Tab)
    assert host.focusWidget() is nxt
