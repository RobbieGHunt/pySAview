"""End-to-end UI integration tests for .pysaview.h5 sessions, dirty state, recent files, CLI, Help, and a11y."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
from PyQt6.QtGui import QDropEvent, QKeySequence
from PyQt6.QtWidgets import QAbstractItemView, QFileDialog, QLabel, QMessageBox

from pySAview.core.session_file import is_session_path
from pySAview.ui.help_dialogs import QuickGuideDialog, ShortcutsDialog, build_about_html, get_app_version
from pySAview.ui.main_window import MainWindow
from pySAview.ui.preferences import MAX_RECENT_PATHS, reset_preferences
from pySAview.ui.preferences_dialog import PreferencesDialog

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "example_data"
EXAMPLE_5572 = EXAMPLE_DIR / "005572.nxs"
EXAMPLE_5594 = EXAMPLE_DIR / "005594.nxs"
EXAMPLE_5560_FILES = (
    "005560_SFM_Data_reduction_summary.txt",
    "005560_uu () SFM.dat",
    "005560_dd () SFM.dat",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wait_offspec(qtbot, view) -> None:
    if view._map is None and not view._jobs:
        view._request_compute()
    qtbot.waitUntil(lambda: view._norm is not None and not view._jobs, timeout=60000)


def _copy_raw_examples(raw_dir: Path) -> tuple[Path, Path, Path, dict[Path, str]]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    p5572 = raw_dir / EXAMPLE_5572.name
    p5594 = raw_dir / EXAMPLE_5594.name
    shutil.copy2(EXAMPLE_5572, p5572)
    shutil.copy2(EXAMPLE_5594, p5594)
    for name in EXAMPLE_5560_FILES:
        shutil.copy2(EXAMPLE_DIR / name, raw_dir / name)
    p5560_sum = raw_dir / EXAMPLE_5560_FILES[0]
    hashes = {p: _sha256(p) for p in (p5572, p5594, *(raw_dir / n for n in EXAMPLE_5560_FILES))}
    return p5572, p5594, p5560_sum, hashes


def test_full_session_roundtrip_after_deleting_sources_across_all_five_tabs(qtbot, tmp_path, monkeypatch):
    """Save .pysaview.h5 from MainWindow, delete all raw sources, reopen in fresh MainWindow, verify all 5 tabs."""
    raw_dir = tmp_path / "raw_experiment"
    p5572, p5594, p5560_sum, raw_hashes = _copy_raw_examples(raw_dir)
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    session_path = session_dir / "pnr_analysis.pysaview.h5"

    settings1 = QSettings(str(tmp_path / "s1.ini"), QSettings.Format.IniFormat)
    win1 = MainWindow(settings=settings1)
    qtbot.addWidget(win1)
    win1.show()

    assert win1.load_file(p5572)
    assert win1.load_file(p5594, make_active=False)
    assert win1.load_file(p5560_sum, make_active=False)
    assert len(win1.loaded_scans) == 3

    key_5572 = str(p5572.resolve())
    key_5594 = str(p5594.resolve())
    key_5560 = next(k for k, s in win1.loaded_scans.items() if s.is_reduced)

    # Uncheck 5594 in Loaded Scans so only 5572 + reduced 5560 are checked overlays
    sfv1 = win1.session_files_view
    for i in range(sfv1.list_files.count()):
        it = sfv1.list_files.item(i)
        if it.data(Qt.ItemDataRole.UserRole) == key_5594:
            it.setCheckState(Qt.CheckState.Unchecked)
    assert sfv1.get_checked_keys() == [key_5572, key_5560]

    # Configure Detector Image on 5572: custom Signal ROI, Background ROI, plasma cmap, locked levels, Log Y X-cut
    win1.set_active_file(key_5572)
    win1.tabs.setCurrentWidget(win1.view_detector)
    det1 = win1.view_detector
    det1.spin_x0.setValue(352)
    det1.spin_x1.setValue(384)
    det1.spin_y0.setValue(290)
    det1.spin_y1.setValue(735)
    det1.btn_apply_roi.click()
    det1.chk_enable_bkg.setChecked(True)
    det1.spin_bkg_x0.setValue(max(0, det1.spin_bkg_x0.value() - 10))
    det1.combo_cmap.setCurrentText("plasma")
    det1.chk_x_cut_log.setChecked(True)
    det1.chk_lock_levels.setChecked(True)
    det1.colorbar.setLevels((0.4, 2.6))
    det1._has_valid_levels = True
    expected_frame0 = det1.reader.read_detector_frame(0).copy()
    expected_frame20 = det1.reader.read_detector_frame(20).copy()

    # Configure Scan Charts + ReductionParams on 5572
    charts1 = win1.view_charts
    charts1.combo_x.setCurrentIndex(charts1.combo_x.findData("Q"))
    charts1.combo_y.setCurrentIndex(charts1.combo_y.findData("ROI_Counts"))
    charts1.combo_norm.setCurrentIndex(charts1.combo_norm.findData("monitor"))
    charts1.combo_symbol_mode.setCurrentIndex(charts1.combo_symbol_mode.findData("scan"))
    charts1.spin_style_controls["u"]["symbol"].setCurrentIndex(
        charts1.spin_style_controls["u"]["symbol"].findData("star")
    )
    charts1.chk_waterfall.setChecked(True)
    charts1.spin_waterfall_spacing.setValue(0.75)
    charts1._on_shade_range_changed(0.25, 0.85)
    charts1.chk_overillumination.setChecked(True)
    charts1.spin_sample_length.setValue(22.0)
    charts1.spin_theta_offset.setValue(0.012)
    charts1.chk_scale_factor.setChecked(True)
    charts1.spin_scale_factor.setValue(3.5)
    charts1.spin_red_curvature.setValue(0.025)

    # Configure 2D Map on 5572 (direct_beam calibration + Qx vs Qz + Smooth + ROI-summed profile)
    win1.tabs.setCurrentWidget(win1.view_offspec)
    _wait_offspec(qtbot, win1.view_offspec)
    off1 = win1.view_offspec
    off1.combo_y_axis.setCurrentIndex(off1.combo_y_axis.findData("q"))
    off1.chk_smooth_map.setChecked(True)
    off1.spin_smooth_sigma.setValue(1.5)
    off1.chk_roi_sum_cut.setChecked(True)
    assert win1.loaded_scans[key_5572].angle_calibration is not None
    expected_cal_dpp = win1.loaded_scans[key_5572].angle_calibration.deg_per_pixel
    expected_cal_x0 = win1.loaded_scans[key_5572].angle_calibration.x0
    expected_curves = [(c.label, c.x.copy(), c.y.copy()) for c in charts1._current_curves]

    # Minimize sidebar and keep active tab = 3 (2D Map)
    sfv1.set_minimized(True)
    assert win1._session_dirty is True
    assert win1.windowTitle().startswith("*")

    # Save session via Save Session As
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(session_path), ""))
    assert win1.save_session_as() is True
    assert session_path.is_file()
    assert is_session_path(session_path)
    assert win1.current_session_path == session_path.resolve()
    assert win1._session_dirty is False
    assert not win1.windowTitle().startswith("*")
    assert session_path.name in win1.windowTitle()

    # Original raw files are strictly untouched
    for path, digest in raw_hashes.items():
        assert _sha256(path) == digest

    # Close win1 cleanly (must not prompt because _session_dirty is False)
    prompted: list[object] = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: prompted.append(a) or QMessageBox.StandardButton.Cancel)
    assert win1.close() is True
    assert prompted == []

    # Delete EVERY external raw measurement file and move the session elsewhere!
    shutil.rmtree(raw_dir)
    assert not raw_dir.exists()
    relocated = tmp_path / "moved_study.pysaview.h5"
    shutil.move(str(session_path), str(relocated))

    # Open in a completely fresh MainWindow (pre-populate a dummy import_directory to prove it is cleared!)
    dummy_folder = tmp_path / "unrelated_import_dir"
    dummy_folder.mkdir()
    settings2 = QSettings(str(tmp_path / "s2.ini"), QSettings.Format.IniFormat)
    win2 = MainWindow(settings=settings2)
    qtbot.addWidget(win2)
    win2.import_directory = dummy_folder
    win2._update_import_folder_ui()
    win2.show()

    assert win2.open_session(relocated) is True
    assert win2.import_directory is None
    assert win2.current_session_path == relocated.resolve()
    assert win2._session_dirty is False
    assert not win2.windowTitle().startswith("*")
    assert win2.session_files_view.ordered_keys() == [key_5572, key_5594, key_5560]
    assert win2.session_files_view.get_checked_keys() == [key_5572, key_5560]
    assert win2._active_scan_key == key_5572
    assert win2.session_files_view.is_minimized is True
    assert win2.tabs.currentIndex() == 3

    # --- Tab 4 (index 3): 2D Map computes directly from embedded root_group with calibration & curvature ---
    off2 = win2.view_offspec
    _wait_offspec(qtbot, off2)
    assert off2._map is not None and off2._norm is not None
    assert off2.combo_y_axis.currentData() == "q"
    assert off2.chk_smooth_map.isChecked() is True
    assert off2.spin_smooth_sigma.value() == pytest.approx(1.5)
    assert off2.chk_roi_sum_cut.isChecked() is True
    assert off2.spin_curvature.value() == pytest.approx(0.025)
    s5572 = win2.loaded_scans[key_5572]
    assert s5572.angle_calibration is not None
    assert s5572.angle_calibration.deg_per_pixel == pytest.approx(expected_cal_dpp)
    assert s5572.angle_calibration.x0 == pytest.approx(expected_cal_x0)
    xs_cut, ys_cut = off2._col_curve.getData()
    assert xs_cut is not None and np.any(np.isfinite(ys_cut) & (ys_cut > 0))

    # --- Tab 2 (index 1): Scan Charts preserves symbols, modes, ROI, reduction, and plotted curves ---
    charts2 = win2.view_charts
    assert charts2.combo_x.currentData() == "Q"
    assert charts2.combo_y.currentData() == "ROI_Counts"
    assert charts2.combo_norm.currentData() == "monitor"
    assert charts2.combo_symbol_mode.currentData() == "scan"
    assert charts2.spin_style_controls["u"]["symbol"].currentData() == "star"
    assert charts2.chk_waterfall.isChecked() is True
    assert charts2.spin_waterfall_spacing.value() == pytest.approx(0.75)
    assert charts2.shade_range == pytest.approx((0.25, 0.85))
    assert s5572.working_detector_roi == pytest.approx((352.0, 384.0, 290.0, 735.0))
    assert s5572.reduction_params.subtract_background is True
    assert s5572.reduction_params.overillumination is True
    assert s5572.reduction_params.sample_length_mm == pytest.approx(22.0)
    assert s5572.reduction_params.theta_offset_deg == pytest.approx(0.012)
    assert s5572.reduction_params.scale_factor == pytest.approx(3.5)
    assert s5572.reduction_params.curvature_rad == pytest.approx(0.025)
    assert len(charts2._current_curves) == len(expected_curves)
    for (exp_lbl, exp_x, exp_y), got_curve in zip(expected_curves, charts2._current_curves):
        assert got_curve.label == exp_lbl
        np.testing.assert_allclose(got_curve.x, exp_x, rtol=1e-12)
        np.testing.assert_allclose(got_curve.y, exp_y, rtol=1e-12)

    # --- Tab 3 (index 2): Detector Image reads frames & preserves colormap / level-lock / profile log ---
    det2 = win2.view_detector
    assert det2.combo_cmap.currentText() == "plasma"
    assert det2.chk_x_cut_log.isChecked() is True
    assert det2.chk_lock_levels.isChecked() is True
    assert tuple(float(v) for v in det2.colorbar.levels()) == pytest.approx((0.4, 2.6))
    np.testing.assert_array_equal(det2.reader.read_detector_frame(0), expected_frame0)
    det2.spin_step.setValue(20)
    np.testing.assert_array_equal(det2.reader.read_detector_frame(20), expected_frame20)

    # --- Tab 1 (index 0): File Hierarchy browses embedded NeXus tree & reduced scan tree ---
    hier2 = win2.view_hierarchy
    assert hier2.tree.topLevelItemCount() >= 1
    prev_title = hier2.reader.read_preview("/entry0/title")
    assert prev_title is not None and "Hydrogen" in (prev_title.text or "")

    # --- Tab 5 (index 4): Metadata & Motors populated from embedded NeXus ---
    meta2 = win2.view_metadata
    assert "5572" in meta2.lbl_exp_details.text()
    assert meta2.table_motors.rowCount() >= 30

    # Switching active scan to embedded reduced 5560 works with zero external files
    win2.set_active_file(key_5560)
    assert win2.view_hierarchy.tree.topLevelItemCount() >= 1
    assert "5560" in win2.view_metadata.lbl_exp_details.text()

    win2.view_offspec.shutdown()


def test_inplace_save_over_open_session_and_refusal_to_overwrite_raw_nxs(qtbot, tmp_path, monkeypatch):
    """Ctrl+S saves atomically over an open .pysaview.h5 keeping readers live; raw .nxs/.h5 overwrite is refused."""
    raw_dir = tmp_path / "raw"
    p5572, p5594, _p5560, raw_hashes = _copy_raw_examples(raw_dir)
    session_path = tmp_path / "live_session.pysaview.h5"

    win = MainWindow()
    qtbot.addWidget(win)
    assert win.load_file(p5572)
    assert win.load_file(p5594, make_active=False)

    # Refusal to overwrite a loaded raw .nxs or plain .h5 file
    errors: list[tuple] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: errors.append(a))
    for bad_target in (p5572, tmp_path / "not_a_session.h5"):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, t=bad_target, **_kw: (str(t), ""))
        assert win.save_session_as() is False
    assert len(errors) == 2
    assert _sha256(p5572) == raw_hashes[p5572]

    # Save initial .pysaview.h5, close, delete raw files, reopen
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(session_path), ""))
    assert win.save_session_as() is True
    assert win.close() is True
    shutil.rmtree(raw_dir)

    win2 = MainWindow()
    qtbot.addWidget(win2)
    assert win2.open_session(session_path) is True
    assert win2._session_dirty is False

    # Edit curvature & unload second scan -> marks dirty -> save in-place via Ctrl+S action
    key_5572 = str(p5572.resolve())
    win2.set_active_file(key_5572)
    win2.view_charts.spin_red_curvature.setValue(0.018)
    assert win2._session_dirty is True
    assert win2.windowTitle().startswith("*")

    # Unload 5572? No, unload 5594 so 5572 stays and test reader stays valid across os.replace!
    win2.set_active_file(str(p5594.resolve()))
    win2.close_active_file()
    assert list(win2.loaded_scans.keys()) == [key_5572]

    errors.clear()
    win2.act_save_session.trigger()
    assert errors == []
    assert win2._session_dirty is False
    assert not win2.windowTitle().startswith("*")

    # Reopened readers inside DetectorView, FileStructureView, and OffSpecularView remain valid!
    assert win2.view_detector.reader.read_detector_frame(5) is not None
    assert win2.view_hierarchy.reader.read_preview("/entry0/title") is not None
    win2.tabs.setCurrentWidget(win2.view_offspec)
    _wait_offspec(qtbot, win2.view_offspec)
    assert win2.view_offspec._map is not None
    win2.view_offspec.shutdown()
    assert win2.close() is True

    # Reload updated session in fresh MainWindow to confirm persisted edits
    win3 = MainWindow()
    qtbot.addWidget(win3)
    assert win3.open_session(session_path) is True
    assert list(win3.loaded_scans.keys()) == [key_5572]
    assert win3.loaded_scans[key_5572].reduction_params.curvature_rad == pytest.approx(0.018)
    assert win3.close() is True


def test_smart_dirty_tracking_and_close_open_prompts(qtbot, tmp_path, monkeypatch):
    """Read-only browsing never prompts; ROI/reduction edits mark dirty and prompt Save/Discard/Cancel."""
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    # 1. Read-only browse: load scan, switch axes/tabs/log/frame -> stays clean, closes with NO prompt
    assert win.load_file(EXAMPLE_5572)
    win.view_charts.combo_x.setCurrentIndex(win.view_charts.combo_x.findData("Q"))
    win.view_charts.chk_log_y.setChecked(False)
    win.tabs.setCurrentIndex(2)
    win.view_detector.spin_step.setValue(10)
    win.tabs.setCurrentIndex(1)
    assert win._session_dirty is False
    assert not win.windowTitle().startswith("*")

    prompts: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _p, title, *_a, **_kw: prompts.append(title) or QMessageBox.StandardButton.Cancel,
    )
    assert win.close() is True
    assert prompts == []

    # 2. Modifying reduction/ROI marks dirty and triggers Save / Discard / Cancel on close & open_session
    win2 = MainWindow()
    qtbot.addWidget(win2)
    win2.show()
    assert win2.load_file(EXAMPLE_5572)
    assert win2._session_dirty is False

    win2.view_charts.chk_overillumination.setChecked(True)
    assert win2._session_dirty is True
    assert win2.windowTitle().startswith("*")

    # Cancel prevents close
    choice = {"btn": QMessageBox.StandardButton.Cancel}
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: choice["btn"])
    assert win2.close() is False
    assert win2.isVisible() is True

    # Cancel also aborts open_session without touching loaded scans
    other_session = tmp_path / "other.pysaview.h5"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(other_session), ""))
    choice["btn"] = QMessageBox.StandardButton.Save
    # Save via closeEvent saves session and closes cleanly
    assert win2.close() is True
    assert other_session.is_file()
    assert win2._session_dirty is False

    # Discard closes cleanly without saving
    win3 = MainWindow()
    qtbot.addWidget(win3)
    win3.show()
    assert win3.load_file(EXAMPLE_5572)
    win3.view_detector.chk_enable_bkg.setChecked(True)
    assert win3._session_dirty is True

    choice["btn"] = QMessageBox.StandardButton.Cancel
    assert win3.open_session(other_session) is False
    assert win3.current_session_path is None

    choice["btn"] = QMessageBox.StandardButton.Discard
    assert win3.close() is True

    # Unloading the last file clears current_session_path & _session_dirty
    win4 = MainWindow()
    qtbot.addWidget(win4)
    assert win4.open_session(other_session) is True
    win4.view_charts.spin_theta_offset.setValue(0.02)
    assert win4._session_dirty is True
    win4.close_active_file()
    assert win4.loaded_scans == {}
    assert win4.current_session_path is None
    assert win4._session_dirty is False
    assert win4.windowTitle() == "pySAview"

    # Explicit AngleCalibration edit in unsaved session also marks dirty
    win5 = MainWindow()
    qtbot.addWidget(win5)
    assert win5.load_file(EXAMPLE_5572)
    assert win5._session_dirty is False
    win5.tabs.setCurrentWidget(win5.view_offspec)
    _wait_offspec(qtbot, win5.view_offspec)
    # Auto-calibration during read-only viewing must NOT mark dirty
    assert win5._session_dirty is False
    win5.view_offspec.btn_mode_pysared.click()
    assert win5._session_dirty is True
    assert win5.windowTitle().startswith("*")
    win5.view_offspec.shutdown()


def test_recent_files_submenu_persistence_missing_cleanup_and_drop_event(qtbot, tmp_path, monkeypatch):
    """Recent Files & Sessions persists up to 10 entries, opens sessions/scans, removes missing files, and clears."""
    settings = QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat)
    session_path = tmp_path / "demo.pysaview.h5"
    copy_nxs = tmp_path / "copy_5572.nxs"
    shutil.copy2(EXAMPLE_5572, copy_nxs)

    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    assert win.load_file(copy_nxs)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_kw: (str(session_path), ""))
    assert win.save_session_as() is True

    # Recent list cap at 10 entries
    for idx in range(15):
        win._add_recent_path(tmp_path / f"extra_{idx:02d}.nxs", save=False)
    win._add_recent_path(copy_nxs, save=False)
    win._add_recent_path(session_path, save=True)
    assert len(win.recent_paths) == MAX_RECENT_PATHS
    assert win.recent_paths[0] == str(session_path.resolve())
    assert win.recent_paths[1] == str(copy_nxs.resolve())
    assert win.close() is True

    # Fresh window restores recent_paths & populates submenu with Clear Recent
    win2 = MainWindow(settings=settings)
    qtbot.addWidget(win2)
    assert win2.recent_paths[:2] == [str(session_path.resolve()), str(copy_nxs.resolve())]
    recent_actions = [a for a in win2.menu_recent.actions() if not a.isSeparator()]
    assert any(a.text() == "Clear Recent" for a in recent_actions)
    assert recent_actions[0].data() == str(session_path.resolve())
    assert recent_actions[1].data() == str(copy_nxs.resolve())

    # Clicking recent scan entry loads scan via start_load_files
    recent_actions[1].trigger()
    qtbot.waitUntil(lambda: not win2._load_jobs, timeout=30000)
    assert str(copy_nxs.resolve()) in win2.loaded_scans

    # Clicking recent session entry opens the session cleanly (releasing copy_nxs handle)
    recent_actions = [a for a in win2.menu_recent.actions() if not a.isSeparator()]
    session_act = next(a for a in recent_actions if a.data() == str(session_path.resolve()))
    session_act.trigger()
    assert win2.current_session_path == session_path.resolve()
    assert len(win2.loaded_scans) == 1

    # Missing recent entry warns and removes itself cleanly
    copy_nxs.unlink()
    warnings: list[tuple] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings.append(a))
    win2._open_recent_path(str(copy_nxs.resolve()))
    assert len(warnings) == 1
    assert str(copy_nxs.resolve()) not in win2.recent_paths

    # Drag-and-drop .pysaview.h5 onto a fresh MainWindow opens the session
    win3 = MainWindow(settings=settings)
    qtbot.addWidget(win3)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(session_path))])
    drop = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win3.dropEvent(drop)
    assert win3.current_session_path == session_path.resolve()
    assert len(win3.loaded_scans) == 1

    # Clear Recent & reset_preferences both clear recent_paths
    win2.clear_recent_paths()
    assert win2.recent_paths == []
    win2._add_recent_path(session_path, save=True)
    assert len(win2.recent_paths) == 1
    reset_preferences(win2)
    assert win2.recent_paths == []


def test_cli_version_missing_path_warning_and_session_launch(tmp_path, monkeypatch, capsys):
    """CLI supports --version, warns on stderr for missing paths, and opens .pysaview.h5 positional arg."""
    from pySAview import app as app_mod

    # 1. --version exits 0 and prints pySAview <version>
    proc = subprocess.run(
        [sys.executable, "-m", "pySAview.app", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert f"pySAview {get_app_version()}" in proc.stdout

    # 2. Missing path prints warning to stderr & .pysaview.h5 dispatches to open_session()
    fake_session = tmp_path / "cli_open.pysaview.h5"
    fake_session.write_bytes(b"placeholder")
    missing = tmp_path / "does_not_exist.nxs"

    calls: dict[str, list] = {"session": [], "files": [], "shown": []}

    class DummyWindow:
        def open_session(self, p):
            calls["session"].append(Path(p))

        def start_load_files(self, paths, **_kw):
            calls["files"].extend(paths)

        def show(self):
            calls["shown"].append(True)

    class DummyApp:
        def exec(self):
            return 0

    monkeypatch.setattr(app_mod, "MainWindow", DummyWindow)
    monkeypatch.setattr(app_mod, "create_app", DummyApp)
    monkeypatch.setattr(sys, "argv", ["pySAview", str(missing), str(fake_session)])

    rc = app_mod.main()
    captured = capsys.readouterr()
    assert rc == 0
    assert "does_not_exist.nxs" in captured.err
    assert calls["session"] == [fake_session.resolve()]
    assert calls["files"] == []
    assert calls["shown"] == [True]


def test_help_dialogs_about_a11y_and_live_font_combo_refresh(qtbot, tmp_path, monkeypatch):
    """Verify Quick Guide (F1), Shortcuts, dynamic About, WCAG/no-inline-font a11y, and refresh_combo_popups."""
    win = MainWindow()
    qtbot.addWidget(win)

    # Shortcuts & menu wiring
    assert win.act_quick_guide.shortcut() == QKeySequence.StandardKey.HelpContents
    assert win.act_open_session.shortcut() == QKeySequence("Ctrl+Shift+O")
    assert win.act_save_session.shortcut() == QKeySequence.StandardKey.Save
    assert win.act_save_session_as.shortcut() == QKeySequence("Ctrl+Shift+S")

    # Quick Guide dialog content (compact 5 plot recipes + session + Flipper + docs links)
    guide = win.show_quick_guide()
    assert isinstance(guide, QuickGuideDialog)
    html_text = guide.browser.toHtml()
    for expected in (
        "1D Reflectivity",
        "Pre-Reduced",
        "Detector Frames",
        "pySAred 1.5.3",
        "2D Off-Specular",
        ".pysaview.h5",
        "Flipper1",
        "docs/user_guide.md",
        "docs/reduction.md",
        "docs/off_specular.md",
    ):
        assert expected in html_text
    guide.close()

    # Keyboard Shortcuts dialog: clean read-only 2-column table of global & per-tab shortcuts
    shortcuts = win.show_shortcuts_dialog()
    assert isinstance(shortcuts, ShortcutsDialog)
    assert shortcuts.table.columnCount() == 2
    assert shortcuts.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    all_rows = [
        (shortcuts.table.item(r, 0).text(), shortcuts.table.item(r, 1).text())
        for r in range(shortcuts.table.rowCount())
    ]
    assert any("Ctrl+S" in k for k, _ in all_rows)
    assert any("F1" == k for k, _ in all_rows)
    assert any("Scan Charts" in a for _, a in all_rows)
    assert any("Detector Image" in a for _, a in all_rows)
    assert any("2D Map" in a for _, a in all_rows)
    shortcuts.close()

    # About dialog has dynamic version and accurate feature summary + docs links
    about_calls: list[tuple] = []
    monkeypatch.setattr(QMessageBox, "about", lambda *a, **kw: about_calls.append(a))
    win.act_about.trigger()
    assert len(about_calls) == 1
    about_html = about_calls[0][2]
    assert about_html == build_about_html()
    assert get_app_version() in about_html
    assert ".pysaview.h5" in about_html
    assert "pySAred 1.5.3" in about_html
    assert "read-only" in about_html.lower()
    assert "docs/user_guide.md" in about_html

    # Accessible names, buddies, and tooltips
    assert win.combo_active_file.accessibleName()
    buddies = [lbl.buddy() for lbl in win.main_toolbar.findChildren(QLabel)]
    assert win.combo_active_file in buddies
    sfv = win.session_files_view
    assert sfv.btn_minimize.accessibleName()
    assert sfv.btn_expand.accessibleName()
    assert sfv.btn_clear_import_folder.accessibleName()
    assert win.act_open_example_reduced.toolTip()
    assert win.act_export_refl_image.toolTip()
    assert win.act_export_offspec_image.toolTip()

    # Zero hardcoded inline font-size or WCAG-failing #64748b / #b45309 in PreferencesDialog & SessionFilesView
    prefs_dlg = PreferencesDialog(win)
    qtbot.addWidget(prefs_dlg)
    for root_widget in (prefs_dlg, sfv):
        for lbl in root_widget.findChildren(QLabel):
            ss = lbl.styleSheet().lower()
            assert "font-size" not in ss, f"Hardcoded font-size in {lbl.text()!r}: {ss}"
            assert "#64748b" not in ss, f"WCAG-failing #64748b in {lbl.text()!r}: {ss}"
            assert "#b45309" not in ss, f"WCAG-failing #b45309 in {lbl.text()!r}: {ss}"

    # Live UI font size change calls refresh_combo_popups and widens combo popups
    called_roots: list[object] = []
    import pySAview.ui.main_window as mw_mod

    orig_refresh = mw_mod.refresh_combo_popups

    def spy_refresh(root):
        called_roots.append(root)
        return orig_refresh(root)

    monkeypatch.setattr(mw_mod, "refresh_combo_popups", spy_refresh)
    win.ui_font_size = 11
    win._apply_app_theme()
    small_popup_w = win.view_charts.combo_norm.view().minimumWidth()

    win.ui_font_size = 20
    win._apply_app_theme()
    large_popup_w = win.view_charts.combo_norm.view().minimumWidth()

    assert win in called_roots
    assert large_popup_w > small_popup_w

    # About dialog adapts link colors to Dark Mode with high contrast
    win.act_dark_mode.setChecked(True)
    about_calls.clear()
    win.act_about.trigger()
    assert len(about_calls) == 1
    assert about_calls[0][2] == build_about_html(is_dark=True)
    assert "#7dd3fc" in about_calls[0][2]
    assert "#0369a1" in build_about_html(is_dark=False)


def test_ctrl_tab_switches_only_top_level_tabs_and_import_folder_skips_sessions(qtbot, tmp_path):
    """Ctrl+Tab / Ctrl+Shift+Tab always cycle MainWindow.tabs (never nested sub-tabs),
    and Import Folder + NexusReader distinguish .pysaview.h5 sessions from raw .h5 data."""
    from PyQt6.QtTest import QTest

    from pySAview.core.import_folder import discover_import_folder_files
    from pySAview.core.nexus_reader import NexusReader
    from pySAview.core.pysared_reader import is_nexus_path, is_supported_scan_path
    from pySAview.ui.help_dialogs import SHORTCUT_ENTRIES

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()
    qtbot.waitExposed(win)

    try:
        # 1. Ctrl+Tab & Ctrl+Shift+Tab from nested Scan Charts & File Hierarchy widgets
        assert any("Ctrl+Tab" in k for k, _ in SHORTCUT_ENTRIES)
        win.workspace_stack.setCurrentWidget(win.tabs)
        for focus_widget in (
            win.view_charts.combo_norm,
            win.view_charts.control_tabs,
            win.view_charts.control_tabs.tabBar(),
            win.view_charts.curve_data_table,
            win.session_files_view.list_files,
        ):
            win.tabs.setCurrentWidget(win.view_charts)
            win.view_charts.control_tabs.setCurrentIndex(0)
            focus_widget.setFocus()
            QTest.keyClick(focus_widget, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
            assert win.tabs.currentWidget() is win.view_detector
            assert win.view_charts.control_tabs.currentIndex() == 0

        win.tabs.setCurrentWidget(win.view_charts)
        win.view_charts.control_tabs.setCurrentIndex(1)
        win.view_charts.combo_norm.setFocus()
        QTest.keyClick(
            win.view_charts.combo_norm,
            Qt.Key.Key_Backtab,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        )
        assert win.tabs.currentWidget() is win.view_hierarchy
        assert win.view_charts.control_tabs.currentIndex() == 1

        # 2. Session vs raw .h5 safety checks in path classifiers, Import Folder, and NexusReader
        assert is_nexus_path("005572.h5") is True
        assert is_nexus_path("work.pysaview.h5") is False
        assert is_supported_scan_path("work.pysaview.h5") is False

        folder = tmp_path / "beamtime"
        folder.mkdir()
        raw_copy = folder / "005572.nxs"
        shutil.copy2(EXAMPLE_5572, raw_copy)
        assert win.load_file(raw_copy)
        sess_path = folder / "saved.pysaview.h5"
        assert win._save_session_to_path(sess_path)
        renamed_sess = folder / "renamed_session.h5"
        shutil.copy2(sess_path, renamed_sess)

        discovered = discover_import_folder_files(folder)
        assert [p.name for p in discovered] == ["005572.nxs"]

        with NexusReader(sess_path) as reader:
            with pytest.raises(ValueError, match="pySAview session file"):
                reader.parse_scan()
    finally:
        win._session_dirty = False
        win.view_offspec.shutdown()

