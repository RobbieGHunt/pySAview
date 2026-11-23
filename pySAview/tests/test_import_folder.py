"""Tests for Import Folder tracking, change detection, live HDF5 growth, and pySAred refresh."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog

from pySAview.core.import_folder import (
    FileSnapshot,
    discover_import_folder_files,
    normalize_path_key,
    plan_folder_refresh,
    stat_file,
)
from pySAview.core.nexus_reader import NexusReader
from pySAview.core.roi_record import ROIRecord
from pySAview.core.source_safety import validate_output_path
from pySAview.ui.main_window import MainWindow


EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "example_data"


def _write_synthetic_nxs(
    path: Path,
    *,
    run_number: int = 100,
    n_frames: int = 5,
    nx: int = 8,
    ny: int = 8,
    roi: tuple[float, float, float, float] = (1.0, 4.0, 1.0, 5.0),
    fill_value: float = 2.0,
) -> Path:
    """Create a compact, valid SuperADAM-style NeXus file with resizable datasets."""
    with h5py.File(path, "w") as f:
        entry = f.create_group("entry0")
        entry["run_number"] = int(run_number)
        entry["title"] = f"Synthetic Scan {run_number}"
        entry["subtitle"] = f"Frames={n_frames}"

        det_grp = entry.create_group("data_scan/detector_data")
        det_data = np.full((n_frames, nx, ny), fill_value, dtype=np.float32)
        det_grp.create_dataset("data", data=det_data, maxshape=(None, nx, ny), chunks=(1, nx, ny))

        inst_det = entry.create_group("SUPERADAM/Detector1")
        inst_det["roi_x0"] = np.array([float(roi[0])])
        inst_det["roi_x1"] = np.array([float(roi[1])])
        inst_det["roi_y0"] = np.array([float(roi[2])])
        inst_det["roi_y1"] = np.array([float(roi[3])])

        sv = entry.create_group("data_scan/scanned_variables")
        th = np.linspace(0.2, 0.2 + 0.05 * max(0, n_frames - 1), n_frames)
        counts = np.full(n_frames, fill_value * nx * ny, dtype=float)
        mon = np.full(n_frames, 1000.0, dtype=float)
        table = np.vstack([th, counts, mon])
        sv.create_dataset("data", data=table, maxshape=(3, None))
        vn = sv.create_group("variables_names")
        vn["name"] = [b"th", b"Detector1", b"Monitor1"]
        vn["unit"] = [b"deg", b"counts", b"counts"]
    return path


def _write_dat(path: Path, rows: list[tuple[float, float, float]]) -> Path:
    lines = [f"{a:.6e}  {i:.6e}  {di:.6e}" for a, i, di in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _wait_loads(qtbot, win: MainWindow) -> None:
    qtbot.waitUntil(lambda: not win._load_jobs, timeout=30000)


# ----------------------------------------------------------------- 1. Discovery & planning


def test_discover_import_folder_filters_and_orders(tmp_path):
    # Supported files (deliberately created out of order)
    _write_synthetic_nxs(tmp_path / "005594.nxs", run_number=5594)
    _write_synthetic_nxs(tmp_path / "005572.nxs", run_number=5572)
    _write_dat(tmp_path / "005560_uu () SFM.dat", [(0.01, 1.0, 0.1)])
    _write_dat(tmp_path / "005560_dd () SFM.dat", [(0.01, 0.9, 0.1)])
    shutil.copy2(
        EXAMPLE_DIR / "005560_SFM_Data_reduction_summary.txt",
        tmp_path / "005560_SFM_Data_reduction_summary.txt",
    )
    _write_dat(tmp_path / "sample_a.dat", [(0.02, 0.5, 0.05)])

    # Non-scan / auxiliary / hidden / nested files that MUST be ignored
    (tmp_path / "notes.txt").write_text("just a note\n", encoding="utf-8")
    (tmp_path / "plot.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "roi.json").write_text("{}", encoding="utf-8")
    (tmp_path / "005560_monitors_time.dat").write_text("1 2 3\n", encoding="utf-8")
    (tmp_path / "005560_2Dmap.dat").write_text("1 2 3\n", encoding="utf-8")
    _write_synthetic_nxs(tmp_path / "._005572.nxs", run_number=5572)
    _write_synthetic_nxs(tmp_path / ".hidden.nxs", run_number=1)
    sub = tmp_path / "subdir"
    sub.mkdir()
    _write_synthetic_nxs(sub / "005599.nxs", run_number=5599)

    found = discover_import_folder_files(tmp_path)
    names = [p.name for p in found]
    assert names == [
        "005560_dd () SFM.dat",
        "005560_SFM_Data_reduction_summary.txt",
        "005560_uu () SFM.dat",
        "005572.nxs",
        "005594.nxs",
        "sample_a.dat",
    ]


def test_plan_folder_refresh_detects_new_size_change_same_mtime_and_removed(tmp_path):
    watch = tmp_path / "watch"
    external = tmp_path / "external"
    watch.mkdir()
    external.mkdir()

    p1 = _write_synthetic_nxs(watch / "000100.nxs", run_number=100, n_frames=4)
    p_ext = _write_synthetic_nxs(external / "009999.nxs", run_number=9999, n_frames=4)

    with NexusReader(p1) as r1:
        s1 = r1.parse_scan()
    with NexusReader(p_ext) as r_ext:
        s_ext = r_ext.parse_scan()

    loaded = {s1.file_path: s1, s_ext.file_path: s_ext}
    snap1 = stat_file(p1)
    assert snap1 is not None
    snaps = {
        normalize_path_key(p1): snap1,
        normalize_path_key(p_ext): stat_file(p_ext),
    }

    # Unchanged
    plan0 = plan_folder_refresh(watch, loaded, snaps)
    assert not plan0.has_changes
    assert plan0.unchanged_count == 1
    assert plan0.removed_scan_keys == []  # external scan untouched

    # Grow p1 on disk AND force mtime_ns back to original value -> size change alone MUST trigger update!
    _write_synthetic_nxs(p1, run_number=100, n_frames=20)
    os.utime(p1, ns=(snap1.mtime_ns, snap1.mtime_ns))
    snap1_grown = stat_file(p1)
    assert snap1_grown is not None
    assert snap1_grown.mtime_ns == snap1.mtime_ns
    assert snap1_grown.size != snap1.size

    plan1 = plan_folder_refresh(watch, loaded, snaps)
    assert plan1.has_changes
    assert plan1.updated_count == 1
    assert plan1.new_count == 0
    assert plan1.unchanged_count == 0
    assert plan1.changed_scan_keys == [s1.file_path]
    assert plan1.to_load == [p1.resolve()]

    # Add a new file and delete p1 -> 1 new, 1 removed, external still untouched
    p2 = _write_synthetic_nxs(watch / "000101.nxs", run_number=101, n_frames=6)
    p1.unlink()
    plan2 = plan_folder_refresh(watch, loaded, snaps)
    assert plan2.new_count == 1
    assert plan2.removed_count == 1
    assert plan2.removed_scan_keys == [s1.file_path]
    assert plan2.to_load == [p2.resolve()]
    assert s_ext.file_path not in plan2.removed_scan_keys


# ----------------------------------------------------------------- 2. Empty folder + async refresh via QAction


def test_set_import_folder_empty_then_add_and_refresh_via_action(qtbot, tmp_path):
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        folder = tmp_path / "live_run"
        folder.mkdir()

        assert not win.act_refresh_import_dir.isEnabled()
        assert not win.session_files_view.btn_refresh_import_folder.isEnabled()

        assert win.set_import_directory(folder)
        assert win.import_directory == folder.resolve()
        assert win.act_refresh_import_dir.isEnabled()
        assert win.act_clear_import_dir.isEnabled()
        assert win.session_files_view.btn_refresh_import_folder.isEnabled()
        assert win.session_files_view.lbl_import_folder.text() == "live_run"
        assert str(folder.resolve()) in win.session_files_view.lbl_import_folder.toolTip()
        assert len(win.loaded_scans) == 0

        # New scan arrives in folder; trigger Refresh via QAction (tests bool arg handling!)
        p1 = _write_synthetic_nxs(folder / "000300.nxs", run_number=300, n_frames=6)
        win.act_refresh_import_dir.trigger()
        _wait_loads(qtbot, win)

        assert str(p1.resolve()) in win.loaded_scans
        assert len(win.loaded_scans[str(p1.resolve())].variables["th"].data) == 6
        assert win.active_file_path == p1.resolve()
    finally:
        win.close()


def test_set_import_folder_dialog_remembers_and_calls_setter(qtbot, tmp_path, monkeypatch):
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        folder = tmp_path / "exp_folder"
        folder.mkdir()
        _write_synthetic_nxs(folder / "000301.nxs", run_number=301, n_frames=5)

        captured = []
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            lambda _parent, _title, start_dir, _opts: captured.append(start_dir) or str(folder),
        )
        win.last_load_directory = str(tmp_path)
        win._on_action_set_import_folder()
        _wait_loads(qtbot, win)

        assert captured == [str(tmp_path)]
        assert win.import_directory == folder.resolve()
        assert win.last_load_directory == str(folder.resolve())
        assert len(win.loaded_scans) == 1
    finally:
        win.close()


# ----------------------------------------------------------------- 3. Skip unchanged & preserve checked state


def test_refresh_skips_unchanged_and_reimports_only_changed_scans(qtbot, tmp_path, monkeypatch):
    folder = tmp_path / "exp"
    folder.mkdir()
    p1 = _write_synthetic_nxs(folder / "000100.nxs", run_number=100, n_frames=5)
    p2 = _write_synthetic_nxs(folder / "000101.nxs", run_number=101, n_frames=5)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        assert win.set_import_directory(folder, sync=True)
        assert len(win.loaded_scans) == 2

        # Uncheck p2 in sidebar
        sfv = win.session_files_view
        for i in range(sfv.list_files.count()):
            it = sfv.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == str(p2.resolve()):
                it.setCheckState(Qt.CheckState.Unchecked)
        assert sfv.get_check_state(str(p1.resolve())) is True
        assert sfv.get_check_state(str(p2.resolve())) is False

        # Spy on NexusReader.parse_scan to prove untouched files are NOT re-parsed
        parsed_paths: list[Path] = []
        orig_parse = NexusReader.parse_scan

        def spy_parse(self_reader):
            parsed_paths.append(self_reader.path.resolve())
            return orig_parse(self_reader)

        monkeypatch.setattr(NexusReader, "parse_scan", spy_parse)

        # Refresh with no changes -> 0 parses!
        plan_noop = win.refresh_import_directory(sync=True)
        assert plan_noop is not None and not plan_noop.has_changes
        assert parsed_paths == []
        assert "up to date" in win.status_bar.currentMessage().lower()

        # Modify ONLY p2 (close its reader? No! Writer in subprocess or direct after release?
        # Here test via direct rewrite while reader is open with locking=False via subprocess!)
        win._release_reader_for_reload(str(p2.resolve()))
        _write_synthetic_nxs(p2, run_number=101, n_frames=12)
        # Re-open old reader to simulate live open state? Better: test live subprocess below;
        # here verify selective re-parse and preserved check state.
        plan_upd = win.refresh_import_directory(sync=True)
        assert plan_upd is not None
        assert plan_upd.updated_count == 1
        assert plan_upd.unchanged_count == 1
        assert parsed_paths == [p2.resolve()]
        assert len(win.loaded_scans[str(p2.resolve())].variables["th"].data) == 12
        # Unchecked state preserved for p2, checked state preserved for p1!
        assert sfv.get_check_state(str(p1.resolve())) is True
        assert sfv.get_check_state(str(p2.resolve())) is False
    finally:
        win.close()


# ----------------------------------------------------------------- 4. Live external HDF5 growth (Windows lock & cache test!)


def test_live_hdf5_growth_from_external_subprocess_refreshes_without_lock_or_stale_cache(qtbot, tmp_path):
    folder = tmp_path / "beamline"
    folder.mkdir()
    p1 = _write_synthetic_nxs(folder / "000500.nxs", run_number=500, n_frames=4, fill_value=3.0)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        assert win.set_import_directory(folder, sync=True)
        key = str(p1.resolve())
        assert key in win.loaded_readers
        assert win.loaded_readers[key].file.mode == "r"
        assert win.loaded_scans[key].detector_shape == (4, 8, 8)
        assert win.view_detector._total_frames == 4

        # Grow the HDF5 file from an EXTERNAL process while MainWindow holds its read-only reader open!
        writer_code = (
            "import h5py, numpy as np, sys\n"
            "p = sys.argv[1]\n"
            "with h5py.File(p, 'r+') as f:\n"
            "    det = f['entry0/data_scan/detector_data/data']\n"
            "    det.resize((10, 8, 8))\n"
            "    det[4:, :, :] = 5.0\n"
            "    sv = f['entry0/data_scan/scanned_variables/data']\n"
            "    sv.resize((3, 10))\n"
            "    sv[0, :] = np.linspace(0.2, 0.65, 10)\n"
            "    sv[1, :] = 100.0\n"
            "    sv[2, :] = 1000.0\n"
            "    f.flush()\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", writer_code, str(p1)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"External writer blocked or failed: {res.stderr}"

        # Refresh asynchronously via FileLoadThread — MUST drop stale HDF5 cache and see all 10 frames!
        plan = win.refresh_import_directory(sync=False)
        assert plan is not None
        assert plan.updated_count == 1
        _wait_loads(qtbot, win)

        refreshed = win.loaded_scans[key]
        assert refreshed.detector_shape == (10, 8, 8)
        assert len(refreshed.variables["th"].data) == 10
        assert win.view_detector._total_frames == 10
        assert win.loaded_readers[key].file.mode == "r"
        # Newly appended frames have fill_value=5.0 inside ROI (1..4, 1..5) => 3*4*5 = 60 counts
        assert refreshed.variables["ROI_Counts"].data[-1] == pytest.approx(60.0)
    finally:
        win.close()


# ----------------------------------------------------------------- 5. Per-scan ROI & reduction invariants on refresh


def test_refresh_preserves_own_fixed_roi_and_never_inherits_to_new_scan(qtbot, tmp_path):
    folder = tmp_path / "roi_invariants"
    folder.mkdir()
    p1 = _write_synthetic_nxs(
        folder / "000200.nxs",
        run_number=200,
        n_frames=6,
        roi=(1.0, 4.0, 1.0, 5.0),
        fill_value=2.0,
    )

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        assert win.set_import_directory(folder, sync=True)
        key1 = str(p1.resolve())
        scan1 = win.loaded_scans[key1]
        assert scan1.detector_roi == (1.0, 4.0, 1.0, 5.0)

        # User applies a scan-specific fixed working ROI and reduction scale factor on scan1
        custom_roi = (2.0, 6.0, 2.0, 7.0)  # 4 x 5 = 20 pixels -> 40 counts/frame at fill=2
        scan1.working_detector_roi = custom_roi
        scan1.working_roi_record = ROIRecord(
            mode="fixed",
            detector_shape=(8, 8),
            frame_count=6,
            bounds=(custom_roi,),
            source_path=key1,
        )
        scan1.reduction_params.scale_factor = 2.5

        # Grow p1 in external subprocess AND add a brand-new scan p2 with its own file ROI
        writer_code = (
            "import h5py, numpy as np, sys\n"
            "with h5py.File(sys.argv[1], 'r+') as f:\n"
            "    det = f['entry0/data_scan/detector_data/data']\n"
            "    det.resize((12, 8, 8))\n"
            "    det[6:, :, :] = 2.0\n"
            "    sv = f['entry0/data_scan/scanned_variables/data']\n"
            "    sv.resize((3, 12))\n"
            "    sv[0, :] = np.linspace(0.2, 0.75, 12)\n"
            "    sv[1, :] = 128.0\n"
            "    sv[2, :] = 1000.0\n"
        )
        res = subprocess.run([sys.executable, "-c", writer_code, str(p1)], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr

        p2 = _write_synthetic_nxs(
            folder / "000201.nxs",
            run_number=201,
            n_frames=8,
            roi=(0.0, 3.0, 0.0, 4.0),
            fill_value=1.0,
        )

        win.refresh_import_directory(sync=True)
        key2 = str(p2.resolve())

        s1_new = win.loaded_scans[key1]
        assert s1_new.detector_shape == (12, 8, 8)
        assert s1_new.detector_roi == (1.0, 4.0, 1.0, 5.0)  # file ROI preserved unmodified
        assert s1_new.working_detector_roi == custom_roi     # scan1's own fixed ROI kept
        assert s1_new.working_roi_record is not None
        assert s1_new.working_roi_record.frame_count == 12
        assert len(s1_new.variables["ROI_Counts"].data) == 12
        assert s1_new.variables["ROI_Counts"].data[-1] == pytest.approx(40.0)
        assert s1_new.reduction_params.scale_factor == pytest.approx(2.5)

        # Brand-new scan2 MUST NOT inherit scan1's ROI or reduction params!
        s2 = win.loaded_scans[key2]
        assert s2.detector_roi == (0.0, 3.0, 0.0, 4.0)
        assert s2.working_detector_roi is None
        assert s2.working_roi_record is None
        assert s2.reduction_params.scale_factor == pytest.approx(1.0)
    finally:
        win.close()


def test_refresh_discards_stale_tracked_roi_when_frame_count_grows(qtbot, tmp_path):
    folder = tmp_path / "tracked_roi"
    folder.mkdir()
    p1 = _write_synthetic_nxs(folder / "000210.nxs", run_number=210, n_frames=4, roi=(1.0, 4.0, 1.0, 5.0))

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        assert win.set_import_directory(folder, sync=True)
        key1 = str(p1.resolve())
        scan1 = win.loaded_scans[key1]
        scan1.working_roi_record = ROIRecord(
            mode="tracked",
            detector_shape=(8, 8),
            frame_count=4,
            bounds=tuple((1.0, 4.0, 1.0, 5.0) for _ in range(4)),
            source_path=key1,
        )
        scan1.working_detector_roi = (1.0, 4.0, 1.0, 5.0)

        writer_code = (
            "import h5py, numpy as np, sys\n"
            "with h5py.File(sys.argv[1], 'r+') as f:\n"
            "    det = f['entry0/data_scan/detector_data/data']\n"
            "    det.resize((8, 8, 8))\n"
            "    det[4:, :, :] = 2.0\n"
            "    sv = f['entry0/data_scan/scanned_variables/data']\n"
            "    sv.resize((3, 8))\n"
            "    sv[0, :] = np.linspace(0.2, 0.55, 8)\n"
            "    sv[1, :] = 128.0\n"
            "    sv[2, :] = 1000.0\n"
        )
        res = subprocess.run([sys.executable, "-c", writer_code, str(p1)], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr

        win.refresh_import_directory(sync=True)
        refreshed = win.loaded_scans[key1]
        assert refreshed.detector_shape == (8, 8, 8)
        assert refreshed.working_roi_record is None  # stale 4-frame tracked ROI safely discarded
        assert refreshed.detector_roi == (1.0, 4.0, 1.0, 5.0)
        assert win.view_detector._total_frames == 8
    finally:
        win.close()


# ----------------------------------------------------------------- 6. pySAred reduced folder refresh


def test_refresh_pysared_reduced_channel_addition_growth_and_removal(qtbot, tmp_path):
    folder = tmp_path / "reduced_dir"
    folder.mkdir()
    uu_dst = folder / "005560_uu () SFM.dat"
    dd_dst = folder / "005560_dd () SFM.dat"
    sum_dst = folder / "005560_SFM_Data_reduction_summary.txt"

    shutil.copy2(EXAMPLE_DIR / "005560_uu () SFM.dat", uu_dst)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        # 1. Start with only uu channel
        assert win.set_import_directory(folder, sync=True)
        assert len(win.loaded_scans) == 1
        scan = next(iter(win.loaded_scans.values()))
        assert scan.is_reduced
        assert list(scan.reduced_info.channels.keys()) == ["uu"]

        # Unchanged refresh is a no-op
        plan0 = win.refresh_import_directory(sync=True)
        assert plan0 is not None and not plan0.has_changes

        # 2. Add dd channel and companion summary -> merges/replaces into 1 two-channel scan
        shutil.copy2(EXAMPLE_DIR / "005560_dd () SFM.dat", dd_dst)
        shutil.copy2(EXAMPLE_DIR / "005560_SFM_Data_reduction_summary.txt", sum_dst)
        plan1 = win.refresh_import_directory(sync=True)
        assert plan1 is not None and plan1.updated_count == 1
        assert len(win.loaded_scans) == 1
        assert win.session_files_view.list_files.count() == 1
        scan2 = next(iter(win.loaded_scans.values()))
        assert list(scan2.reduced_info.channels.keys()) == ["uu", "dd"]
        assert scan2.reduced_info.summary is not None
        assert scan2.reduced_info.wavelength == pytest.approx(5.183)
        dd_points_before = len(scan2.reduced_info.channels["dd"].qz)

        # Next refresh is a no-op
        plan2 = win.refresh_import_directory(sync=True)
        assert plan2 is not None and not plan2.has_changes

        # 3. Grow dd.dat by appending a valid 4-column row (file size increases!) -> re-imported
        with open(dd_dst, "a", encoding="utf-8") as handle:
            handle.write("1.750000e-01  1.000000e-06  2.000000e-07  3.500000e-03\n")
        plan3 = win.refresh_import_directory(sync=True)
        assert plan3 is not None and plan3.updated_count == 1
        scan3 = next(iter(win.loaded_scans.values()))
        assert len(scan3.reduced_info.channels["dd"].qz) == dd_points_before + 1

        # 4. Delete dd.dat -> scan cleanly updates back to [uu] only (no ghost dd channel)
        dd_dst.unlink()
        plan4 = win.refresh_import_directory(sync=True)
        assert plan4 is not None and plan4.updated_count == 1
        assert len(win.loaded_scans) == 1
        scan4 = next(iter(win.loaded_scans.values()))
        assert list(scan4.reduced_info.channels.keys()) == ["uu"]

        # 5. Delete uu.dat too (leaving only orphaned summary) -> scan cleanly removed
        uu_dst.unlink()
        plan5 = win.refresh_import_directory(sync=True)
        assert plan5 is not None and plan5.removed_count == 1
        assert len(win.loaded_scans) == 0
        assert win.session_files_view.list_files.count() == 0
    finally:
        win.close()


# ----------------------------------------------------------------- 7. External scans preserved, Clear, sizing, source safety


def test_refresh_preserves_external_scans_and_clear_keeps_loaded(qtbot, tmp_path):
    watch = tmp_path / "watch"
    other = tmp_path / "other"
    watch.mkdir()
    other.mkdir()

    p_watch = _write_synthetic_nxs(watch / "000400.nxs", run_number=400, n_frames=5)
    p_other = _write_synthetic_nxs(other / "000900.nxs", run_number=900, n_frames=5)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        assert win.set_import_directory(watch, sync=True)
        assert win.load_file(p_other, make_active=False)
        assert len(win.loaded_scans) == 2

        # Delete watched file and refresh -> watched file removed, external file untouched
        win._release_reader_for_reload(str(p_watch.resolve()))
        p_watch.unlink()
        plan = win.refresh_import_directory(sync=True)
        assert plan is not None and plan.removed_count == 1
        assert str(p_watch.resolve()) not in win.loaded_scans
        assert str(p_other.resolve()) in win.loaded_scans

        # Clear import folder -> disables refresh, retains loaded scans
        win.clear_import_directory()
        assert win.import_directory is None
        assert not win.act_refresh_import_dir.isEnabled()
        assert not win.session_files_view.btn_refresh_import_folder.isEnabled()
        assert str(p_other.resolve()) in win.loaded_scans
    finally:
        win.close()


def test_long_import_folder_path_does_not_widen_window_and_keeps_source_guard(qtbot, qapp, tmp_path):
    deep_folder = tmp_path / ("VeryLongExperimentDirectoryIdentifier_" * 2)
    deep_folder.mkdir()
    p1 = _write_synthetic_nxs(deep_folder / "000700.nxs", run_number=700, n_frames=4)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        win.show()
        qapp.processEvents()
        orig_w = win.width()
        orig_min = win.minimumSizeHint().width()

        assert win.set_import_directory(deep_folder, sync=True)
        qapp.processEvents()
        assert win.minimumSizeHint().width() <= orig_min + 16
        assert win.width() <= orig_w + 16
        assert str(deep_folder.resolve()) in win.session_files_view.lbl_import_folder.toolTip()

        # Imported file is protected by the source-path write guard
        with pytest.raises(ValueError):
            validate_output_path(p1, win._loaded_source_paths())
    finally:
        win.close()
