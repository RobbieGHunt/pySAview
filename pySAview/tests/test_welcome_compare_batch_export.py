"""Tests for Empty-State Welcome Card, Multi-Scan Metadata Comparison, and Batch Export."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from pySAview.core.metadata_comparison import MISSING, build_metadata_comparison
from pySAview.core.models import MotorInfo, ScanData, ScanMetadata, ScanVariable
from pySAview.core.roi_record import load_roi
from pySAview.tests.test_processing_ui import read_table, scan
from pySAview.ui.batch_export_dialog import (
    BatchExportConfig,
    BatchExportDialog,
    build_scan_stems,
    execute_batch_export,
    plan_batch_export_paths,
)
from pySAview.ui.main_window import MainWindow
from pySAview.ui.metadata_view import MetadataView
from pySAview.ui.scan_plot_view import ScanPlotView
from pySAview.ui.welcome_view import WelcomeView

EXAMPLE_5572 = Path(__file__).resolve().parent.parent / "example_data" / "005572.nxs"
EXAMPLE_5594 = Path(__file__).resolve().parent.parent / "example_data" / "005594.nxs"


def _make_rich_scan(
    path: str,
    *,
    run_number: int,
    title: str,
    flipper1: list[int],
    flipper2: list[int] | None = None,
    temp_k: float = 295.0,
    field_t: float = 0.0,
    pol_tr: float = 128.0,
    ana_tr: float = -22.22,
    s1h: float = 0.5,
) -> ScanData:
    s = scan(path)
    n = len(flipper1)
    s.metadata = ScanMetadata(
        run_number=run_number,
        title=title,
        subtitle=f"Sub {run_number}",
        start_time="2026-12-01 10:00:00",
        duration=120.0,
        mode="time",
        preset=1.0,
        reactor_power=58.0,
        sample_id=f"SAMPLE_{run_number}",
        environment_variables={"cryostat/temp": temp_k, "magnet/field": field_t},
    )
    s.variables["th"].data = np.linspace(0.2, 1.4, n)
    s.variables["tth"] = ScanVariable(9, "tth", "2th", "deg", "", 0, True, np.linspace(0.4, 2.8, n))
    s.variables["Detector1"].data = np.linspace(1000.0, 100.0, n)
    s.variables["Monitor1"].data = np.full(n, 10000.0)
    s.variables["Count"].data = np.full(n, 1.0)
    s.variables["Flipper1"] = ScanVariable(3, "Flipper1", "F1", "", "", 0, False, np.asarray(flipper1, dtype=float))
    if flipper2 is not None:
        s.variables["Flipper2"] = ScanVariable(4, "Flipper2", "F2", "", "", 0, False, np.asarray(flipper2, dtype=float))
    s.motors = {
        "pol_tr": MotorInfo("pol_tr", pol_tr, pol_tr, 0.0, "mm"),
        "ana_tr": MotorInfo("ana_tr", ana_tr, ana_tr, 0.0, "mm"),
        "s1h": MotorInfo("s1h", s1h, s1h, 0.0, "mm"),
        "s2h": MotorInfo("s2h", 0.5, 0.5, 0.0, "mm"),
        "sam_z": MotorInfo("sam_z", 1.25, 1.25, 0.0, "mm"),
    }
    s.has_detector_2d = True
    s.detector_shape = (n, 128, 64)
    s.detector_roi = (20.0, 40.0, 10.0, 50.0)
    s.working_detector_roi = (22.0, 42.0, 12.0, 48.0)
    return s


# ---------------------------------------------------------------------------
# 1. Empty-State Welcome Card
# ---------------------------------------------------------------------------


def test_welcome_view_signals_recent_list_and_theme(qtbot):
    w = WelcomeView()
    qtbot.addWidget(w)

    fired: list[str] = []
    w.open_files_requested.connect(lambda: fired.append("open"))
    w.set_import_folder_requested.connect(lambda: fired.append("folder"))
    w.open_session_requested.connect(lambda: fired.append("session"))
    w.open_examples_requested.connect(lambda: fired.append("examples"))
    w.quick_guide_requested.connect(lambda: fired.append("guide"))
    w.open_recent_requested.connect(lambda p: fired.append(f"recent:{p}"))

    w.btn_open.click()
    w.btn_folder.click()
    w.btn_session.click()
    w.btn_examples.click()
    w.btn_quick_guide.click()
    assert fired == ["open", "folder", "session", "examples", "guide"]

    assert w.recent_frame.isHidden()
    paths = [f"/data/exp/00{i}.nxs" for i in range(7)]
    paths[1] = "/data/exp/work.pysaview.h5"
    w.set_recent_paths(paths, max_items=5)
    assert not w.recent_frame.isHidden()
    assert len(w._recent_buttons) == 5
    assert "[Session]" in w._recent_buttons[1][0].text()

    w._recent_buttons[1][0].click()
    assert fired[-1] == "recent:/data/exp/work.pysaview.h5"

    w.set_recent_paths([])
    assert w.recent_frame.isHidden()

    for dark in (False, True):
        w.set_theme(dark)
        for child in w.findChildren(QWidget):
            assert not re.search(r"font-size\s*:", child.styleSheet())


def test_main_window_toggles_welcome_card_and_tabs(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "welcome.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        # Empty workspace displays welcome_view and compresses cleanly
        assert win.workspace_stack.currentWidget() is win.welcome_view
        assert win.minimumSizeHint().width() <= 250
        assert win.minimumSizeHint().height() <= 200

        # Loading a scan switches to tabs
        assert win.load_file(EXAMPLE_5572)
        assert win.workspace_stack.currentWidget() is win.tabs

        # Unloading all scans returns cleanly to welcome_view
        win.unload_all_files()
        assert win.workspace_stack.currentWidget() is win.welcome_view
    finally:
        win.view_offspec.shutdown()


# ---------------------------------------------------------------------------
# 2. Multi-Scan Metadata Comparison
# ---------------------------------------------------------------------------


def test_build_metadata_comparison_core_ordering_diffs_and_tsv():
    s_nr = _make_rich_scan(
        "/exp/003526.nxs",
        run_number=3526,
        title="NR Run",
        flipper1=[0, 0, 0, 0],
        temp_k=295.0,
        field_t=0.0,
        pol_tr=162.75,
        ana_tr=90.9,
        s1h=0.5,
    )
    s_4ch = _make_rich_scan(
        "/exp/005790.nxs",
        run_number=5790,
        title="4ch Run",
        flipper1=[1, 1, 0, 0],
        flipper2=[1, 0, 0, 1],
        temp_k=10.0,
        field_t=0.5,
        pol_tr=128.0,
        ana_tr=-8.0,
        s1h=0.8,
    )
    # Deliberately pass out of scan-number order to confirm deterministic ordering
    table = build_metadata_comparison([s_4ch, s_nr])
    assert table.scan_headers == ("#3526", "#5790")

    by_param = {r.parameter: r for r in table.rows}
    assert by_param["Polarization"].values == ("NR (unpolarized)", "4-ch PNR (uu, ud, dd, du)")
    assert by_param["Polarization"].differs is True
    assert by_param["temp"].category == "Environment"
    assert by_param["temp"].values == ("295", "10")
    assert by_param["temp"].differs is True
    assert by_param["pol_tr (mm)"].category == "Optics & Slits"
    assert by_param["pol_tr (mm)"].differs is True
    assert by_param["sam_z (mm)"].category == "Motors"
    assert by_param["sam_z (mm)"].differs is False

    tsv = table.to_tsv_text()
    assert "Category\tParameter\tDiffers\t#3526\t#5790" in tsv.splitlines()[0]
    assert "Polarization\tYes\tNR (unpolarized)\t4-ch PNR (uu, ud, dd, du)" in tsv


def test_metadata_view_compare_mode_filtering_copy_and_export(qtbot, tmp_path, monkeypatch):
    s_nr = _make_rich_scan(
        str(tmp_path / "003526.nxs"),
        run_number=3526,
        title="NR Run",
        flipper1=[0, 0, 0, 0],
        temp_k=295.0,
        pol_tr=162.75,
        ana_tr=90.9,
    )
    s_2ch = _make_rich_scan(
        str(tmp_path / "005572.nxs"),
        run_number=5572,
        title="2ch Run",
        flipper1=[0, 1, 0, 1],
        temp_k=10.0,
        pol_tr=128.0,
        ana_tr=-22.22,
    )

    view = MetadataView()
    qtbot.addWidget(view)
    view.set_data(s_nr)
    view.set_loaded_scans({s_nr.file_path: s_nr, s_2ch.file_path: s_2ch}, [s_nr.file_path, s_2ch.file_path])

    assert "Compare Scans (2)" in view.btn_mode_compare.text()
    view.btn_mode_compare.click()
    assert view.mode_stack.currentIndex() == 1
    assert view.table_compare.columnCount() == 4  # Category, Parameter, #3526, #5572

    total_rows = view.table_compare.rowCount()
    assert total_rows > 10

    # Differences only hides identical rows (such as sam_z and Reactor Power)
    view.chk_diff_only.setChecked(True)
    visible_diff = [r for r in range(total_rows) if not view.table_compare.isRowHidden(r)]
    assert 0 < len(visible_diff) < total_rows
    visible_params = {view.table_compare.item(r, 1).text() for r in visible_diff}
    assert "Polarization" in visible_params
    assert "sam_z (mm)" not in visible_params

    # Filter narrows further
    view.filter_compare.setText("pol_tr")
    visible_filtered = [r for r in range(total_rows) if not view.table_compare.isRowHidden(r)]
    assert len(visible_filtered) == 1
    assert view.table_compare.item(visible_filtered[0], 1).text() == "pol_tr (mm)"

    # Copy TSV copies only visible rows
    assert view.copy_comparison_tsv()
    clip = QApplication.clipboard().text()
    assert "pol_tr (mm)" in clip
    assert "sam_z" not in clip

    # Export TSV writes guarded file
    out_file = tmp_path / "compare_out.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out_file), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    saved = view.export_comparison_tsv()
    assert saved == out_file and out_file.is_file()
    header, rows = read_table(out_file)
    assert len(rows) == 1 and rows[0]["Parameter"] == "pol_tr (mm)"

    # Theme switch restyles cleanly with zero hardcoded font-size
    for dark in (False, True):
        view.set_theme(dark)
        for child in view.findChildren(QWidget):
            assert not re.search(r"font-size\s*:", child.styleSheet())


# ---------------------------------------------------------------------------
# 3. Batch Export ('Export All…')
# ---------------------------------------------------------------------------


def test_batch_export_stems_planning_execution_and_source_guard(qtbot, tmp_path):
    src_nr = tmp_path / "src" / "003526.nxs"
    src_2ch = tmp_path / "src" / "005572.nxs"
    src_nr.parent.mkdir(parents=True, exist_ok=True)
    src_nr.write_bytes(b"nr-source")
    src_2ch.write_bytes(b"pnr-source")

    s_nr = _make_rich_scan(str(src_nr), run_number=3526, title="Pure NR", flipper1=[0, 0, 0, 0])
    s_2ch = _make_rich_scan(str(src_2ch), run_number=5572, title="2ch PNR", flipper1=[0, 1, 0, 1])

    # Duplicate stem disambiguation check
    dup_stems = build_scan_stems(["a", "b"], {"a": s_nr, "b": _make_rich_scan(str(tmp_path / "other" / "003526.nxs"), run_number=3526, title="Dup", flipper1=[0, 0])})
    assert dup_stems == {"a": "003526_1", "b": "003526_2"}

    charts = ScanPlotView()
    qtbot.addWidget(charts)
    charts.resize(900, 600)
    charts.add_scan(s_nr)
    charts.add_scan(s_2ch)
    charts.chk_waterfall.setChecked(True)
    charts.set_overlay_keys([s_nr.file_path, s_2ch.file_path])

    out_dir = tmp_path / "exports"
    cfg = BatchExportConfig(
        output_dir=out_dir,
        selected_keys=[s_nr.file_path, s_2ch.file_path],
        subfolder_per_scan=False,
        export_pysared_dat=True,
        dat_angle_mode="Qz",
        dat_include_resolution=True,
        export_reflectivity_tsv=True,
        tsv_mode="both",
        export_chart_image=True,
        image_format="png",
        chart_combined=True,
        chart_per_scan=True,
        export_metadata_tsv=True,
        export_roi_json=True,
    )

    loaded = {s_nr.file_path: s_nr, s_2ch.file_path: s_2ch}
    planned = plan_batch_export_paths(cfg, loaded)
    planned_names = {p.name for p in planned}
    assert "003526 () SFM.dat" in planned_names
    assert "005572_uu () SFM.dat" in planned_names
    assert "005572_dd () SFM.dat" in planned_names
    assert "003526_reflectivity.txt" in planned_names
    assert "reflectivity_combined.txt" in planned_names
    assert "reflectivity_overlay.png" in planned_names
    assert "metadata_comparison.txt" in planned_names
    assert "003526_roi.json" in planned_names

    res = execute_batch_export(
        cfg,
        view_charts=charts,
        loaded_scans=loaded,
        source_paths=[str(src_nr), str(src_2ch)],
    )
    assert not res.errors, res.errors
    written_names = {p.name for p in res.written_files}
    assert "003526 () SFM.dat" in written_names
    assert "003526_SFM_Data_reduction_summary.txt" in written_names
    assert "005572_uu () SFM.dat" in written_names
    assert "005572_dd () SFM.dat" in written_names
    assert "005572_SFM_Data_reduction_summary.txt" in written_names
    assert "003526_reflectivity.txt" in written_names
    assert "005572_reflectivity.txt" in written_names
    assert "reflectivity_combined.txt" in written_names
    assert "reflectivity_overlay.png" in written_names
    assert "003526_reflectivity.png" in written_names
    assert "005572_reflectivity.png" in written_names
    assert "metadata_comparison.txt" in written_names
    assert "003526_roi.json" in written_names
    assert "005572_roi.json" in written_names

    # Images are valid PNGs; ROI JSON round-trips cleanly
    assert (out_dir / "reflectivity_overlay.png").read_bytes().startswith(b"\x89PNG")
    assert (out_dir / "003526_reflectivity.png").read_bytes().startswith(b"\x89PNG")
    roi_rec = load_roi(out_dir / "003526_roi.json")
    assert roi_rec.mode == "fixed" and roi_rec.bounds == ((22.0, 42.0, 12.0, 48.0),)

    # ScanPlotView original overlay keys and waterfall state are fully restored
    assert charts.chk_waterfall.isChecked() is True
    assert charts._overlay_keys == [s_nr.file_path, s_2ch.file_path]

    # Source measurement files remain completely untouched
    assert src_nr.read_bytes() == b"nr-source"
    assert src_2ch.read_bytes() == b"pnr-source"

    # Subfolder-per-scan mode puts individual outputs under <out>/<stem>/
    sub_dir = tmp_path / "sub_exports"
    cfg_sub = BatchExportConfig(
        output_dir=sub_dir,
        selected_keys=[s_nr.file_path],
        subfolder_per_scan=True,
        export_pysared_dat=True,
        export_reflectivity_tsv=True,
        tsv_mode="per_scan",
        export_chart_image=False,
    )
    res_sub = execute_batch_export(
        cfg_sub,
        view_charts=charts,
        loaded_scans=loaded,
        source_paths=[str(src_nr), str(src_2ch)],
    )
    assert not res_sub.errors
    assert (sub_dir / "003526" / "003526 () SFM.dat").is_file()
    assert (sub_dir / "003526" / "003526_reflectivity.txt").is_file()


def test_batch_export_dialog_ui_and_main_window_action(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "batch.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        assert win.load_file(EXAMPLE_5572)
        assert win.load_file(EXAMPLE_5594)
        titles = [a.text() for a in win.menu_export.actions() if not a.isSeparator()]
        assert any("Export &All" in t for t in titles)

        # Metadata comparison receives both loaded scans automatically
        assert "Compare Scans (2)" in win.view_metadata.btn_mode_compare.text()

        dlg = BatchExportDialog(
            win,
            loaded_scans=win.loaded_scans,
            checked_keys=win.session_files_view.get_checked_keys(),
            view_charts=win.view_charts,
            view_offspec=win.view_offspec,
            source_paths=win._loaded_source_paths(),
            is_dark=win.is_dark_mode,
        )
        qtbot.addWidget(dlg)
        assert dlg.list_scans.count() == 2
        assert len(dlg.selected_scan_keys()) == 2
        dlg.edit_dir.setText(str(tmp_path / "out"))
        assert dlg.btn_export.isEnabled()
        assert "file(s) will be written" in dlg.lbl_preview.text()

        # Unchecking all scans disables Export All cleanly
        dlg._set_all_scans_checked(False)
        assert not dlg.btn_export.isEnabled()
    finally:
        win.view_offspec.shutdown()


def test_f2_shortcuts_dialog_and_pyqtgraph_plot_shortcuts(qtbot, tmp_path):
    """F2 opens Keyboard & Plot Shortcuts, PyQtGraph controls are documented, and L/F work across plot tabs."""
    from PyQt6.QtGui import QKeySequence
    from pySAview.ui.help_dialogs import SHORTCUT_ENTRIES, ShortcutsDialog

    settings = QSettings(str(tmp_path / "shortcuts.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        assert win.act_shortcuts.shortcut() == QKeySequence("F2")

        keys = [k for k, _ in SHORTCUT_ENTRIES]
        actions = [a for _, a in SHORTCUT_ENTRIES]
        assert "F2" in keys
        assert "L" in keys and "F" in keys
        assert any("PyQtGraph" in a and "Right-drag" in k for k, a in SHORTCUT_ENTRIES)
        assert any("PyQtGraph" in a and "Mouse wheel" in k for k, a in SHORTCUT_ENTRIES)
        assert any("PyQtGraph" in a and "axis" in k.lower() for k, a in SHORTCUT_ENTRIES)
        assert any("PyQtGraph" in a and "Right-click" in k for k, a in SHORTCUT_ENTRIES)

        dlg = ShortcutsDialog(win, is_dark=False)
        qtbot.addWidget(dlg)
        assert dlg.table.rowCount() == len(SHORTCUT_ENTRIES)

        # WelcomeView Shortcuts (F2) button emits shortcuts_requested
        fired: list[bool] = []
        win.welcome_view.shortcuts_requested.connect(lambda: fired.append(True))
        win.welcome_view.btn_shortcuts.click()
        assert fired == [True]

        # Detector Image & 2D Map L/F shortcuts toggle log scale and respect input focus
        assert win.load_file(EXAMPLE_5572)
        det = win.view_detector
        log_before = det.chk_log_img.isChecked()
        det._toggle_log_shortcut()
        assert det.chk_log_img.isChecked() != log_before
        det._fit_view_shortcut()

        off = win.view_offspec
        off_log_before = off.chk_log.isChecked()
        off._toggle_log_shortcut()
        assert off.chk_log.isChecked() != off_log_before
        off._fit_view_shortcut()
    finally:
        win.view_offspec.shutdown()
