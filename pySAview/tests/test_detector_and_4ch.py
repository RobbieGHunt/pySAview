"""Regression tests for 4-channel polarization parity, Detector Image upgrades, 2D Map overlays/cuts, a11y, and session hooks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from pySAview.core.nexus_reader import NexusReader
from pySAview.core.off_specular import AsymmetryMap, SummedSpinMap
from pySAview.core.reduction.curvature import apply_curvature_by_spin
from pySAview.core.reduction.polarization import (
    has_four_channel_flippers,
    pair_spin_frames,
    select_frames,
)
from pySAview.ui.detector_view import DetectorView
from pySAview.ui.file_structure_view import FileStructureView
from pySAview.ui.main_window import MainWindow
from pySAview.ui.metadata_view import MetadataView
from pySAview.ui.off_specular_view import CUT_HINT, OffSpecularView

EXAMPLE_5572 = Path(__file__).resolve().parent.parent / "example_data" / "005572.nxs"


def _write_synthetic_4ch_nxs(
    path: Path,
    *,
    n_angles: int = 16,
    nx: int = 128,
    ny: int = 32,
    include_flipper2: bool = True,
    constant_f1: int | None = None,
) -> Path:
    """Create a synthetic SuperADAM NeXus scan with 4-channel (uu, ud, dd, du) or 2-channel frames."""
    states = [(1, 1), (1, 0), (0, 0), (0, 1)] if include_flipper2 else [(1, 1), (0, 1)]
    if constant_f1 is not None:
        states = [(constant_f1, 1)]
    n_frames = n_angles * len(states)

    th = np.zeros(n_frames, dtype=float)
    tth = np.zeros(n_frames, dtype=float)
    f1 = np.zeros(n_frames, dtype=float)
    f2 = np.zeros(n_frames, dtype=float)
    mon = np.full(n_frames, 1000.0, dtype=float)
    cnt = np.full(n_frames, 2.0, dtype=float)
    det = np.zeros((n_frames, nx, ny), dtype=np.uint32)

    # Distinct intensities per spin state + tilted Kiessig-like ridge inside ROI + direct beam streak
    state_levels = {(1, 1): 1000, (1, 0): 200, (0, 0): 500, (0, 1): 100}
    angles = np.linspace(0.25, 2.25, n_angles)
    x_grid = np.arange(nx, dtype=float)

    idx = 0
    for a_i, ang in enumerate(angles):
        for s1, s2 in states:
            th[idx] = ang
            tth[idx] = 2.0 * ang
            f1[idx] = float(s1)
            f2[idx] = float(s2)
            base_amp = state_levels[(s1, s2)]
            # Specular peak centered at x=48 inside ROI [42, 56), slightly shifted with angle
            spec_profile = base_amp * np.exp(-0.5 * ((x_grid - 48.0) / 1.8) ** 2)
            # Direct-beam streak moving across detector with 2*theta
            db_center = 48.0 + 18.0 * (2.0 * ang)
            db_profile = 150.0 * np.exp(-0.5 * ((x_grid - db_center) / 1.4) ** 2)
            row_vals = np.rint(spec_profile + db_profile + 2.0).astype(np.uint32)
            det[idx, :, 8:24] = row_vals[:, None]
            # Put higher total counts on later frames to verify level-lock across frames
            if a_i >= n_angles // 2:
                det[idx, 47:50, 12:20] += np.uint32(3000)
            idx += 1

    with h5py.File(path, "w") as h5:
        e0 = h5.create_group("entry0")
        e0.attrs["NX_class"] = "NXentry"
        e0["run_number"] = 999001
        e0["title"] = "Synthetic 4ch PNR"
        e0["subtitle"] = "4-channel parity test"
        ds = e0.create_group("data_scan")
        dd = ds.create_group("detector_data")
        dd.create_dataset(
            "data",
            data=det,
            chunks=(1, nx, ny),
            compression="gzip",
            compression_opts=4,
            fillvalue=0,
        )
        sv = ds.create_group("scanned_variables")
        cols = [th, tth, mon, cnt, f1]
        names = [b"th", b"tth", b"Monitor1", b"Count", b"Flipper1"]
        units = [b"deg", b"deg", b"counts", b"s", b""]
        if include_flipper2:
            cols.append(f2)
            names.append(b"Flipper2")
            units.append(b"")
        sv.create_dataset("data", data=np.vstack(cols))
        vn = sv.create_group("variables_names")
        vn.create_dataset("name", data=np.array(names, dtype="S16"))
        vn.create_dataset("unit", data=np.array(units, dtype="S16"))

        # ROI matching displayed (x0=42, x1=56, y0=8, y1=24) in SuperADAM NeXus convention
        inst = e0.create_group("SUPERADAM/Detector1")
        inst.create_dataset("roi_x0", data=np.array([42.0], dtype=float))
        inst.create_dataset("roi_x1", data=np.array([56.0], dtype=float))
        inst.create_dataset("roi_y0", data=np.array([8.0], dtype=float))
        inst.create_dataset("roi_y1", data=np.array([24.0], dtype=float))
    return path


def _wait_offspec(qtbot, view: OffSpecularView) -> None:
    view._request_compute()
    qtbot.waitUntil(lambda: view._norm is not None and not view._jobs, timeout=60000)


# ----------------------------------------------------------------- 1. Core polarization 4-channel tests
def test_select_frames_2ch_and_written_mask():
    f1 = np.array([1, 0, 1, 0, 1, 0])
    written = np.array([True, True, True, False, True, True])

    np.testing.assert_array_equal(select_frames(6, f1, "all"), [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(select_frames(6, f1, "all", written), [0, 1, 2, 4, 5])
    np.testing.assert_array_equal(select_frames(6, f1, "up"), [0, 2, 4])
    np.testing.assert_array_equal(select_frames(6, f1, "down", written), [1, 5])
    np.testing.assert_array_equal(select_frames(6, f1, "uu"), [0, 2, 4])
    np.testing.assert_array_equal(select_frames(6, f1, "dd", written), [1, 5])
    # 2-channel data has no spin-flip states
    assert select_frames(6, f1, "ud").size == 0
    assert select_frames(6, f1, "du").size == 0
    # None flipper returns all usable frames
    np.testing.assert_array_equal(select_frames(6, None, "up", written), [0, 1, 2, 4, 5])
    with pytest.raises(ValueError):
        select_frames(6, f1, "bogus")


def test_select_frames_4ch_superadam_convention():
    # Cycle: uu(1,1), ud(1,0), dd(0,0), du(0,1), repeated twice
    f1 = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    f2 = np.array([1, 0, 0, 1, 1, 0, 0, 1])
    written = np.array([True, True, True, True, True, False, True, True])
    assert has_four_channel_flippers(f1, f2)

    np.testing.assert_array_equal(select_frames(8, f1, "uu", flipper2=f2), [0, 4])
    np.testing.assert_array_equal(select_frames(8, f1, "ud", flipper2=f2), [1, 5])
    np.testing.assert_array_equal(select_frames(8, f1, "dd", flipper2=f2), [2, 6])
    np.testing.assert_array_equal(select_frames(8, f1, "du", flipper2=f2), [3, 7])
    # Written mask excludes frame 5 (ud)
    np.testing.assert_array_equal(select_frames(8, f1, "ud", written, flipper2=f2), [1])
    # 'up'/'down' map safely to uu/dd on 4-channel data (never mixing SF states)
    np.testing.assert_array_equal(select_frames(8, f1, "up", flipper2=f2), [0, 4])
    np.testing.assert_array_equal(select_frames(8, f1, "down", flipper2=f2), [2, 6])
    # Inactive Flipper2 (constant 1) falls back cleanly to 2-channel behavior
    f2_inactive = np.ones(8)
    np.testing.assert_array_equal(select_frames(8, f1, "up", flipper2=f2_inactive), [0, 1, 4, 5])
    assert select_frames(8, f1, "ud", flipper2=f2_inactive).size == 0


def test_pair_spin_frames_4ch_nsf_and_sf_strict_isolation():
    # Two angles, each with interleaved [uu(1,1), ud(1,0), dd(0,0), du(0,1)], plus a 3rd angle missing dd
    th = np.array([0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5])
    tth = 2.0 * th
    f1 = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0])
    f2 = np.array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1])  # angle 1.5 has uu(8), ud(9), du(10) -- NO dd!
    written = np.ones(th.size, dtype=bool)
    written[7] = False  # mark du at angle 1.0 unwritten

    # NSF must pair uu(1,1) with dd(0,0) ONLY -- NEVER pairing uu(8) with du(10)!
    uu_idx, dd_idx = pair_spin_frames(th, tth, f1, written, flipper2=f2, pair="nsf")
    np.testing.assert_array_equal(uu_idx, [0, 4])
    np.testing.assert_array_equal(dd_idx, [2, 6])
    assert np.all((f1[uu_idx] == 1) & (f2[uu_idx] == 1))
    assert np.all((f1[dd_idx] == 0) & (f2[dd_idx] == 0))

    # SF must pair ud(1,0) with du(0,1) ONLY, skipping unwritten frame 7
    ud_idx, du_idx = pair_spin_frames(th, tth, f1, written, flipper2=f2, pair="sf")
    np.testing.assert_array_equal(ud_idx, [1, 9])
    np.testing.assert_array_equal(du_idx, [3, 10])
    assert np.all((f1[ud_idx] == 1) & (f2[ud_idx] == 0))
    assert np.all((f1[du_idx] == 0) & (f2[du_idx] == 1))

    # 2-channel fallback: nsf pairs F1=1 with F1=0, sf returns empty
    u2, d2 = pair_spin_frames(th[:4], tth[:4], np.array([1, 0, 1, 0]), pair="nsf")
    np.testing.assert_array_equal(u2, [0, 2])
    np.testing.assert_array_equal(d2, [1, 3])
    sfa, sfb = pair_spin_frames(th[:4], tth[:4], np.array([1, 0, 1, 0]), pair="sf")
    assert sfa.size == 0 and sfb.size == 0

    with pytest.raises(ValueError):
        pair_spin_frames(th, tth, f1, pair="invalid")


# ----------------------------------------------------------------- 2. DetectorView 4-channel + features
def test_detector_view_4ch_spin_filter_labels_and_empty_filter_notice(qtbot, tmp_path):
    nxs_4ch = _write_synthetic_4ch_nxs(tmp_path / "syn_4ch.nxs", n_angles=6)
    view = DetectorView()
    qtbot.addWidget(view)

    with NexusReader(nxs_4ch) as reader:
        scan = reader.parse_scan()
        view.set_data(reader, scan)
        view.show()
        qtbot.wait(20)

        modes = [view.combo_spin_filter.itemData(i) for i in range(view.combo_spin_filter.count())]
        assert modes == ["all", "uu", "ud", "dd", "du", "sum"]

        expected_labels = {
            "uu": "uu (OFF/OFF)",
            "ud": "ud (OFF/ON)",
            "dd": "dd (ON/ON)",
            "du": "du (ON/OFF)",
        }
        frames_by_mode = {}
        for mode, label in expected_labels.items():
            view.combo_spin_filter.setCurrentIndex(view.combo_spin_filter.findData(mode))
            assert len(view._filtered_indices) == 6
            assert label in view.lbl_frame_info.text()
            frames_by_mode[mode] = view._current_frame_data.copy()

        # Sum mode pairs uu + dd ONLY (not mixing ud/du)
        view.combo_spin_filter.setCurrentIndex(view.combo_spin_filter.findData("sum"))
        assert len(view._filtered_indices) == 6
        assert "uu+dd (NSF sum)" in view.lbl_frame_info.text()
        np.testing.assert_array_equal(view._current_frame_data, frames_by_mode["uu"] + frames_by_mode["dd"])

    # Empty spin filter must NOT silently fall back to showing all frames
    nxs_up_only = _write_synthetic_4ch_nxs(tmp_path / "up_only.nxs", n_angles=4, include_flipper2=False, constant_f1=1)
    with NexusReader(nxs_up_only) as reader_up:
        scan_up = reader_up.parse_scan()
        view.set_data(reader_up, scan_up)
        view.combo_spin_filter.setCurrentIndex(view.combo_spin_filter.findData("down"))
        assert view._filtered_indices == []
        assert view._current_frame_data is None
        assert "No frames match" in view.lbl_frame_info.text()


def test_detector_colorbar_lock_levels_and_auto_levels(qtbot, tmp_path):
    nxs_path = _write_synthetic_4ch_nxs(tmp_path / "levels.nxs", n_angles=6, include_flipper2=False)
    view = DetectorView()
    qtbot.addWidget(view)

    with NexusReader(nxs_path) as reader:
        scan = reader.parse_scan()
        view.set_data(reader, scan)
        view.show()
        qtbot.wait(20)

        assert view.combo_cmap.currentText() == "viridis"
        assert view.colorbar is not None
        # Font size & theme style colorbar axis cleanly
        view.set_plot_font_size(14)
        view.set_theme(True)
        assert view.colorbar.axis.style["tickFont"].pointSizeF() == pytest.approx(14.0)
        view.set_theme(False)

        # Frame 0 has lower max intensity than the last frame (which adds +3000 counts)
        view.spin_step.setValue(0)
        lv_frame0 = tuple(float(v) for v in view.colorbar.levels())
        view.spin_step.setValue(view.spin_step.maximum())
        lv_last = tuple(float(v) for v in view.colorbar.levels())
        assert lv_last[1] > lv_frame0[1]

        # Locking levels preserves custom levels across frame stepping
        custom_lv = (0.25, 2.75)
        view.colorbar.setLevels(custom_lv)
        view.chk_lock_levels.setChecked(True)
        view.spin_step.setValue(0)
        assert tuple(float(v) for v in view.colorbar.levels()) == pytest.approx(custom_lv, abs=1e-6)
        assert tuple(float(v) for v in view.img_item.levels) == pytest.approx(custom_lv, abs=1e-6)

        # Auto Levels button refits to current frame
        view.btn_auto_levels.click()
        assert tuple(float(v) for v in view.colorbar.levels()) == pytest.approx(lv_frame0, abs=1e-6)


def test_detector_profile_log_y_export_copy_and_source_guard(qtbot, tmp_path, monkeypatch):
    nxs_path = _write_synthetic_4ch_nxs(tmp_path / "profiles.nxs", n_angles=4, include_flipper2=False)
    digest = hashlib.sha256(nxs_path.read_bytes()).hexdigest()
    view = DetectorView()
    qtbot.addWidget(view)

    errors = []
    infos = []
    chosen = {"path": None}
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(chosen["path"]), "TSV (*.tsv)"))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: errors.append(a))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a))

    with NexusReader(nxs_path) as reader:
        scan = reader.parse_scan()
        view.set_data(reader, scan)
        view.show()
        qtbot.wait(20)

        # Toggle Log Y on both profile plots
        view.chk_x_cut_log.setChecked(True)
        view.chk_y_cut_log.setChecked(True)
        assert view.plot_x_cut.getPlotItem().getAxis("left").logMode is True
        assert view.plot_y_cut.getPlotItem().getAxis("left").logMode is True

        # Source-file overwrite guard blocks writing over .nxs
        chosen["path"] = nxs_path
        assert view.export_profile("x") is None
        assert len(errors) == 1
        assert hashlib.sha256(nxs_path.read_bytes()).hexdigest() == digest

        # Export X and Y profiles to separate TSV files (linear counts, '#' metadata header)
        out_x = tmp_path / "x_profile.tsv"
        chosen["path"] = out_x
        assert view.export_profile("x") == out_x
        x_lines = out_x.read_text(encoding="utf-8").splitlines()
        assert any(ln.startswith("# Source:") for ln in x_lines)
        assert any("Log Y display does not modify exported values" in ln for ln in x_lines)
        data_lines = [ln for ln in x_lines if not ln.startswith("#")]
        assert data_lines[0] == "XPixel\tCounts\tStdUncertainty"
        assert len(data_lines) > 5

        out_y = tmp_path / "y_profile.tsv"
        chosen["path"] = out_y
        assert view.export_profile("y") == out_y
        y_lines = [ln for ln in out_y.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        assert y_lines[0] == "YPixel\tCounts\tStdUncertainty"
        assert len(y_lines) > 5

        # Clipboard copy matches TSV format
        assert view.copy_profile_to_clipboard("x") is True
        clip = QApplication.clipboard().text()
        assert "XPixel\tCounts\tStdUncertainty" in clip
        assert view.copy_profile_to_clipboard("y") is True
        assert "YPixel\tCounts\tStdUncertainty" in QApplication.clipboard().text()


def test_detector_keyboard_stepping_respects_spinbox_focus_and_play_untouched(qtbot, tmp_path):
    nxs_path = _write_synthetic_4ch_nxs(tmp_path / "keys.nxs", n_angles=5, include_flipper2=False)
    view = DetectorView()
    qtbot.addWidget(view)

    with NexusReader(nxs_path) as reader:
        scan = reader.parse_scan()
        view.set_data(reader, scan)
        view.show()
        qtbot.waitExposed(view)

        # Left/Right on plot_2d steps frames
        view.plot_2d.setFocus()
        QApplication.processEvents()
        assert view.spin_step.value() == 0
        qtbot.keyClick(view.plot_2d, Qt.Key.Key_Right)
        assert view.spin_step.value() == 1
        qtbot.keyClick(view.plot_2d, Qt.Key.Key_Left)
        assert view.spin_step.value() == 0

        # Focusing spin_x0 must NOT hijack arrow keys to step frames
        view.spin_x0.setFocus()
        QApplication.processEvents()
        qtbot.keyClick(view.spin_x0, Qt.Key.Key_Right)
        assert view.spin_step.value() == 0

        # Play button remains untouched (icon-only, toggles _play_timer cleanly)
        assert view.btn_play.text() == ""
        view._toggle_play()
        assert view._play_timer.isActive()
        view._toggle_play()
        assert not view._play_timer.isActive()


def test_detector_view_reuses_persistent_cut_items_and_lru_frame_cache(qtbot, tmp_path, monkeypatch):
    nxs_a = _write_synthetic_4ch_nxs(tmp_path / "cache_a.nxs", n_angles=14, include_flipper2=False)
    nxs_b = _write_synthetic_4ch_nxs(tmp_path / "cache_b.nxs", n_angles=3, include_flipper2=False)
    view = DetectorView()
    qtbot.addWidget(view)

    with NexusReader(nxs_a) as reader_a, NexusReader(nxs_b) as reader_b:
        read_calls_a: list[int] = []
        orig_read_a = reader_a.read_detector_frame

        def _counting_read_a(idx: int):
            read_calls_a.append(int(idx))
            return orig_read_a(idx)

        monkeypatch.setattr(reader_a, "read_detector_frame", _counting_read_a)

        scan_a = reader_a.parse_scan()
        view.set_data(reader_a, scan_a)
        view.show()
        qtbot.wait(20)

        # Capture persistent 1D cut item identities
        x_curve = view._x_cut_curve
        x_bkg_curve = view._x_cut_bkg_curve
        y_curve = view._y_cut_curve
        sig_band = view._x_cut_sig_band
        bkg_band = view._x_cut_bkg_band
        initial_x_item_count = len(view.plot_x_cut.getPlotItem().items)
        initial_y_item_count = len(view.plot_y_cut.getPlotItem().items)

        # Step through frames and verify persistent cut items are reused (not destroyed/recreated)
        assert read_calls_a == [0]
        view.spin_step.setValue(1)
        view.spin_step.setValue(2)
        assert read_calls_a == [0, 1, 2]
        assert view._x_cut_curve is x_curve
        assert view._x_cut_bkg_curve is x_bkg_curve
        assert view._y_cut_curve is y_curve
        assert view._x_cut_sig_band is sig_band
        assert view._x_cut_bkg_band is bkg_band
        assert len(view.plot_x_cut.getPlotItem().items) == initial_x_item_count
        assert len(view.plot_y_cut.getPlotItem().items) == initial_y_item_count

        # Revisiting cached frames hits _frame_cache without reading HDF5 again
        view.spin_step.setValue(1)
        view.spin_step.setValue(0)
        assert read_calls_a == [0, 1, 2]
        assert len(view._frame_cache) == 3

        # Signal ROI edits and BKG ROI toggles/edits reuse the exact same persistent items
        view.spin_x0.setValue(40)
        view.spin_x1.setValue(58)
        assert view._x_cut_curve is x_curve
        assert view._y_cut_curve is y_curve
        assert view._x_cut_sig_band is sig_band
        assert view._x_cut_bkg_band is bkg_band
        assert not sig_band.isVisible() and not bkg_band.isVisible()

        view.chk_enable_bkg.setChecked(True)
        view.spin_bkg_x0.setValue(65)
        view.spin_bkg_x1.setValue(80)
        assert view._x_cut_curve is x_curve
        assert view._x_cut_bkg_curve is x_bkg_curve
        assert view._y_cut_curve is y_curve
        assert view._x_cut_sig_band is sig_band
        assert view._x_cut_bkg_band is bkg_band
        assert sig_band.isVisible() and bkg_band.isVisible()
        assert sig_band.getRegion() == pytest.approx((40.0, 58.0))
        assert bkg_band.getRegion() == pytest.approx((65.0, 80.0))
        assert len(view.plot_x_cut.getPlotItem().items) == initial_x_item_count
        assert len(view.plot_y_cut.getPlotItem().items) == initial_y_item_count

        view.chk_enable_bkg.setChecked(False)
        assert not sig_band.isVisible() and not bkg_band.isVisible()
        assert view._x_cut_sig_band is sig_band
        assert view._x_cut_bkg_band is bkg_band

        # Stepping across more frames than _frame_cache_max keeps LRU cache bounded
        for step in range(len(view._filtered_indices)):
            view.spin_step.setValue(step)
        assert len(view._frame_cache) == view._frame_cache_max
        assert all(key[1] == id(reader_a) for key in view._frame_cache)

        # Switching to a different reader clears the previous reader's cached frames
        scan_b = reader_b.parse_scan()
        view.set_data(reader_b, scan_b)
        assert len(view._frame_cache) == 1
        assert all(key[1] == id(reader_b) for key in view._frame_cache)


def test_detector_compute_auto_levels_finite_and_nonfinite(qtbot):
    view = DetectorView()
    qtbot.addWidget(view)

    def _reference_levels(arr: np.ndarray) -> tuple[float, float]:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return (0.0, 1.0)
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1.0
        return (lo, hi)

    cases = [
        np.array([[1.0, 4.5], [2.0, 9.25]], dtype=np.float32),
        np.array([[0, 10, 250], [5, 100, 1000]], dtype=np.uint32),
        np.full((4, 4), 7.5, dtype=np.float64),
        np.zeros((3, 3), dtype=np.float32),
        np.empty((0, 0), dtype=np.float32),
        np.array([[np.nan, 2.0], [5.5, np.nan]], dtype=np.float32),
        np.array([[-np.inf, 1.25, np.nan], [8.75, np.inf, 3.0]], dtype=np.float64),
        np.array([[np.nan, np.inf], [-np.inf, np.nan]], dtype=np.float64),
        np.array([[np.nan, 3.5], [np.inf, 3.5]], dtype=np.float32),
    ]
    for arr in cases:
        got = view._compute_auto_levels(arr)
        expected = _reference_levels(arr)
        assert got == pytest.approx(expected, rel=0.0, abs=1e-6)


# ----------------------------------------------------------------- 3. OffSpecularView 4-channel + curvature + cuts
def test_offspec_view_4ch_modes_curvature_export_and_format(qtbot, tmp_path):
    nxs_4ch = _write_synthetic_4ch_nxs(tmp_path / "map_4ch.nxs", n_angles=14)
    view = OffSpecularView()
    qtbot.addWidget(view)
    try:
        with NexusReader(nxs_4ch) as reader:
            scan = reader.parse_scan()
        view.set_data(scan)
        view.show()
        _wait_offspec(qtbot, view)

        modes = [view.combo_spin.itemData(i) for i in range(view.combo_spin.count())]
        assert modes == ["all", "uu", "ud", "dd", "du", "sum", "asym", "sum_sf", "asym_sf"]
        assert view.combo_spin.currentData() == "uu"
        assert view._norm.values.shape == (14, 128)

        # Check all single-spin, sum, and asymmetry modes
        for m in ("uu", "ud", "dd", "du"):
            view.combo_spin.setCurrentIndex(view.combo_spin.findData(m))
            assert view._norm is not None and view._norm.values.shape == (14, 128)

        # NSF sum (uu + dd) and SF sum (ud + du)
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("sum"))
        assert isinstance(view._norm, SummedSpinMap) and view._norm.values.shape == (14, 128)
        hdr_nsf, cols_nsf, _ = view.export_table()
        assert cols_nsf[:2] == ["Frame", "PartnerFrame"]
        assert any("pooled uu + dd" in ln for ln in hdr_nsf)

        view.combo_spin.setCurrentIndex(view.combo_spin.findData("sum_sf"))
        assert isinstance(view._norm, SummedSpinMap) and view._norm.values.shape == (14, 128)
        hdr_sf, _, _ = view.export_table()
        assert any("pooled ud + du" in ln for ln in hdr_sf)

        # NSF asymmetry (uu - dd)/(uu + dd) ~ +1/3 at specular x=48 on early frames
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("asym"))
        assert isinstance(view._norm, AsymmetryMap)
        assert "uu+dd" in view.spin_min_counts.prefix()
        assert view._norm.values[1, 48] == pytest.approx((1000 - 500) / (1000 + 500), abs=0.05)
        assert "(uu " in view._format_value(1, 48) and "/ dd " in view._format_value(1, 48)

        # SF asymmetry (ud - du)/(ud + du) ~ +1/3 at specular x=48 on early frames
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("asym_sf"))
        assert isinstance(view._norm, AsymmetryMap)
        assert "ud+du" in view.spin_min_counts.prefix()
        assert view._norm.values[1, 48] == pytest.approx((200 - 100) / (200 + 100), abs=0.05)
        assert "(ud " in view._format_value(1, 48) and "/ du " in view._format_value(1, 48)
        hdr_asf, _, _ = view.export_table()
        assert any("ud+du" in ln for ln in hdr_asf)

        # 'all' mode refuses overlapping angle map with informative message
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("all"))
        assert view._th_geom is None and "one spin state" in view.lbl_notice.text()

        # Curvature correction passes flipper2 -> isolates all 4 channels identically to core apply_curvature_by_spin
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("ud"))
        scan.reduction_params.curvature_rad = 0.08
        view.refresh_reduction()
        expected_all = apply_curvature_by_spin(
            view._map.counts,
            scan.variables["Flipper1"].data,
            view._map.written,
            0.08,
            (42, 56),
            flipper2=scan.variables["Flipper2"].data,
        )
        ud_frames = select_frames(
            view._map.n_frames,
            scan.variables["Flipper1"].data,
            "ud",
            flipper2=scan.variables["Flipper2"].data,
        )
        np.testing.assert_allclose(view._norm.values, expected_all[ud_frames])
    finally:
        view.shutdown()


def test_offspec_1d_cut_export_copy_overlays_and_nudging(qtbot, tmp_path, monkeypatch):
    digest = hashlib.sha256(EXAMPLE_5572.read_bytes()).hexdigest()
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        win.load_file(EXAMPLE_5572)
        view = win.view_offspec
        win.tabs.setCurrentWidget(view)
        _wait_offspec(qtbot, view)

        # Accessibility tooltips, hints & calibration summary label
        assert "Crosshair" in CUT_HINT and "⌖" not in CUT_HINT
        assert "exported data" in view.spin_min_counts.toolTip() and "CSV" not in view.spin_min_counts.toolTip()
        assert "Qx = 0" in view.chk_show_db.toolTip() and "ROI" in view.chk_show_db.toolTip()
        assert len(view.lbl_cal_summary.text()) > 10
        assert bool(view.lbl_cal_summary.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)

        # Overlay pen styles: theta view -> Direct beam (DotLine), Signal ROI (SolidLine)
        assert view._roi_items[0].opts["pen"].style() == Qt.PenStyle.DotLine
        assert view._roi_items[1].opts["pen"].style() == Qt.PenStyle.SolidLine
        # Enable BKG ROI -> cyan dashed overlay
        scan = win.loaded_scans[str(EXAMPLE_5572.resolve())]
        scan.reduction_params.subtract_background = True
        view._draw_roi_overlay()
        assert view._roi_items[-1].opts["pen"].style() == Qt.PenStyle.DashLine

        # Alpha view: Specular is DashDotLine white in normal mode, dark slate #0f172a in Spin Asymmetry mode
        view.combo_y_axis.setCurrentIndex(view.combo_y_axis.findData("alpha"))
        spec_pen_norm = view._roi_items[0].opts["pen"]
        assert spec_pen_norm.style() == Qt.PenStyle.DashDotLine
        assert spec_pen_norm.color().name().lower() == "#ffffff"
        assert view._roi_items[1].opts["pen"].style() == Qt.PenStyle.DotLine

        view.combo_spin.setCurrentIndex(view.combo_spin.findData("asym"))
        spec_pen_asym = view._roi_items[0].opts["pen"]
        assert spec_pen_asym.style() == Qt.PenStyle.DashDotLine
        assert spec_pen_asym.color().name().lower() == "#0f172a"
        view.combo_spin.setCurrentIndex(view.combo_spin.findData("up"))

        # Cut line styles: Horizontal dashed, Vertical dash-dot
        assert view.line_row.pen.style() == Qt.PenStyle.DashLine
        assert view.line_x.pen.style() == Qt.PenStyle.DashDotLine

        # ROI-summed profile color darkens on Light Mode (#b45309) and brightens on Dark Mode (#f59e0b)
        view.chk_roi_sum_cut.setChecked(True)
        assert view._col_curve.opts["pen"].color().name().lower() == "#b45309"
        win.act_dark_mode.setChecked(True)
        assert view._col_curve.opts["pen"].color().name().lower() == "#f59e0b"
        win.act_dark_mode.setChecked(False)
        view.chk_roi_sum_cut.setChecked(False)

        # Colorbar & axis font size preserved across axis switches and theme toggles
        view.set_plot_font_size(15)
        assert view.colorbar.axis.style["tickFont"].pointSizeF() == pytest.approx(15.0)
        view.combo_y_axis.setCurrentIndex(view.combo_y_axis.findData("q"))
        assert "15pt" in view.plot.getPlotItem().getAxis("bottom").labelStyle.get("font-size", "")
        assert view.colorbar.axis.style["tickFont"].pointSizeF() == pytest.approx(15.0)

        # Drop cuts and test keyboard nudging
        view.combo_y_axis.setCurrentIndex(view.combo_y_axis.findData("th"))
        view.btn_drop_cuts.click()
        r0, x0 = view._sel_row, view._sel_x
        assert view.nudge_cut(d_row=2, d_x=5) is True
        assert (view._sel_row, view._sel_x) == (r0 + 2, x0 + 5)

        # Export Cuts (TSV) & Copy Cut + source-file guard
        errors = []
        infos = []
        chosen = {"path": None}
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(chosen["path"]), "TSV (*.tsv)"))
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: errors.append(a))
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a))

        chosen["path"] = EXAMPLE_5572
        assert view.export_cuts_data() is None
        assert len(errors) == 1
        assert hashlib.sha256(EXAMPLE_5572.read_bytes()).hexdigest() == digest

        out_cuts = tmp_path / "map_cuts.tsv"
        chosen["path"] = out_cuts
        assert view.export_cuts_data() == out_cuts
        text = out_cuts.read_text(encoding="utf-8")
        assert "# Source:" in text
        assert "# Sample curvature: gamma =" in text
        assert "# Axes:" in text
        assert "Cut\tCoordinateAxis\tCoordinate\tValue" in text

        # Copy Cut to clipboard works cleanly in Q mode too
        view.combo_y_axis.setCurrentIndex(view.combo_y_axis.findData("q"))
        assert view.copy_cuts_to_clipboard() is True
        clip = QApplication.clipboard().text()
        assert "Constant Qz" in clip and "Constant Qx" in clip
    finally:
        win.view_offspec.shutdown()


# ----------------------------------------------------------------- 4. FileStructureView & MetadataView a11y + Ctrl+F
def test_file_structure_and_metadata_a11y_viridis_and_ctrl_f(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        win.load_file(EXAMPLE_5572)
        win.show()
        qtbot.waitExposed(win)

        hier = win.view_hierarchy
        assert hier.btn_minimize_tree.accessibleName()
        assert hier.btn_expand_tree.accessibleName()
        assert hier.btn_copy.maximumWidth() > 110
        assert hier.attr_table.maximumHeight() > 135
        assert hier.right_splitter.count() == 2

        # Ctrl+F helper expands minimized tree and focuses search_input
        win.tabs.setCurrentWidget(hier)
        QApplication.processEvents()
        hier.set_tree_minimized(True)
        assert hier.is_tree_minimized is True
        hier.focus_search()
        assert hier.is_tree_minimized is False
        assert hier.search_input.hasFocus()

        # MetadataView buddy, accessible names, and Ctrl+F focus_search
        meta = win.view_metadata
        win.tabs.setCurrentWidget(meta)
        assert meta.lbl_motors_header.buddy() is meta.filter_motor
        assert meta.filter_motor.accessibleName()
        meta.focus_search()
        assert meta.filter_motor.hasFocus()

        # Zero hardcoded 'font-size: 11px' across all 4 views in both Light & Dark mode
        for dark in (False, True):
            win.act_dark_mode.setChecked(dark)
            for v in (win.view_detector, win.view_offspec, win.view_hierarchy, win.view_metadata):
                for child in v.findChildren(type(win.view_detector.lbl_frame_info)):
                    assert "font-size: 11px" not in child.styleSheet()
        win.act_dark_mode.setChecked(False)
    finally:
        win.view_offspec.shutdown()


# ----------------------------------------------------------------- 5. Session state hooks round-trip
def test_detector_and_offspec_session_state_roundtrip(qtbot):
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        win.load_file(EXAMPLE_5572)
        det = win.view_detector
        off = win.view_offspec

        # Configure DetectorView state
        win.tabs.setCurrentWidget(det)
        det.show()
        qtbot.wait(20)
        det.combo_cmap.setCurrentText("plasma")
        det.chk_log_img.setChecked(False)
        det.chk_show_roi.setChecked(False)
        det.combo_spin_filter.setCurrentIndex(det.combo_spin_filter.findData("down"))
        det.colorbar.setLevels((10.0, 250.0))
        det.chk_lock_levels.setChecked(True)
        det.chk_x_cut_log.setChecked(True)
        det.chk_y_cut_log.setChecked(True)

        det_state = det.get_session_state()
        det_json = json.dumps(det_state, allow_nan=False)

        # Reset DetectorView controls, then restore
        det.combo_cmap.setCurrentText("viridis")
        det.chk_lock_levels.setChecked(False)
        det.chk_log_img.setChecked(True)
        det.chk_show_roi.setChecked(True)
        det.chk_x_cut_log.setChecked(False)
        det.chk_y_cut_log.setChecked(False)
        det.combo_spin_filter.setCurrentIndex(det.combo_spin_filter.findData("all"))

        det.apply_session_state(json.loads(det_json))
        assert det.combo_cmap.currentText() == "plasma"
        assert det.chk_log_img.isChecked() is False
        assert det.chk_show_roi.isChecked() is False
        assert det.combo_spin_filter.currentData() == "down"
        assert det.chk_lock_levels.isChecked() is True
        assert tuple(float(v) for v in det.colorbar.levels()) == pytest.approx((10.0, 250.0), abs=1e-6)
        assert det.chk_x_cut_log.isChecked() is True
        assert det.chk_y_cut_log.isChecked() is True

        # Configure OffSpecularView state
        win.tabs.setCurrentWidget(off)
        _wait_offspec(qtbot, off)
        off.combo_spin.setCurrentIndex(off.combo_spin.findData("down"))
        off.combo_norm.setCurrentIndex(off.combo_norm.findData("monitor"))
        off.combo_y_axis.setCurrentIndex(off.combo_y_axis.findData("q"))
        off.combo_cmap.setCurrentText("inferno")
        off.chk_log.setChecked(False)
        off.chk_show_roi.setChecked(False)
        off.chk_show_db.setChecked(False)
        off.chk_smooth_map.setChecked(True)
        off.spin_smooth_sigma.setValue(2.0)
        off.spin_wavelength.setValue(4.75)
        off.btn_drop_cuts.click()
        off.chk_roi_sum_cut.setChecked(True)

        off_state = off.get_session_state()
        off_json = json.dumps(off_state, allow_nan=False)

        # Reset OffSpecularView controls, then restore
        off.combo_spin.setCurrentIndex(off.combo_spin.findData("up"))
        off.combo_norm.setCurrentIndex(off.combo_norm.findData("raw"))
        off.combo_y_axis.setCurrentIndex(off.combo_y_axis.findData("th"))
        off.combo_cmap.setCurrentText("viridis")
        off.chk_log.setChecked(True)
        off.chk_show_roi.setChecked(True)
        off.chk_show_db.setChecked(True)
        off.chk_smooth_map.setChecked(False)
        off.spin_wavelength.setValue(5.21)
        off.btn_drop_cuts.setChecked(False)
        off.chk_roi_sum_cut.setChecked(False)

        off.apply_session_state(json.loads(off_json))
        assert off.combo_spin.currentData() == "down"
        assert off.combo_norm.currentData() == "monitor"
        assert off.combo_y_axis.currentData() == "q"
        assert off.combo_cmap.currentText() == "inferno"
        assert off.chk_log.isChecked() is False
        assert off.chk_show_roi.isChecked() is False
        assert off.chk_show_db.isChecked() is False
        assert off.chk_smooth_map.isChecked() is True
        assert off.spin_smooth_sigma.value() == pytest.approx(2.0)
        assert off.spin_wavelength.value() == pytest.approx(4.75)
        assert off.btn_cut_h.isChecked() is True and off.btn_cut_v.isChecked() is True
        assert off._crosshair_placed is True
        assert off.chk_roi_sum_cut.isChecked() is True

        # Defensive resilience against None / unknown / invalid values
        det.apply_session_state(None)
        det.apply_session_state({"colormap": "nonexistent", "locked_levels": "bad"})
        off.apply_session_state(None)
        off.apply_session_state({"axes": "nope", "wavelength": -5, "smooth_sigma": float("nan")})
    finally:
        win.view_offspec.shutdown()


def test_pure_unpolarized_nr_detected_across_views_and_export(qtbot, tmp_path):
    """Pure unpolarized NR (constant Flipper1=0, Flipper2=0) is identified consistently across views."""
    from pySAview.core.export_tables import write_pysared_dat
    from pySAview.core.models import MotorInfo
    from pySAview.core.reduction.polarization import (
        describe_scan_polarization,
        detect_scan_polarization_mode,
    )
    from pySAview.ui.metadata_view import MetadataView
    from pySAview.ui.scan_plot_view import ScanPlotView
    from pySAview.ui.session_files_view import SessionFilesView

    nxs_nr = _write_synthetic_4ch_nxs(
        tmp_path / "003526.nxs",
        n_angles=6,
        include_flipper2=False,
        constant_f1=0,
    )
    det = DetectorView()
    off = OffSpecularView()
    charts = ScanPlotView()
    meta = MetadataView()
    sidebar = SessionFilesView()
    for w in (det, off, charts, meta, sidebar):
        qtbot.addWidget(w)

    try:
        with NexusReader(nxs_nr) as reader:
            scan = reader.parse_scan()
            scan.motors["pol_tr"] = MotorInfo("pol_tr", 162.75, 162.75, 0.0, "mm")
            scan.motors["ana_tr"] = MotorInfo("ana_tr", 90.9, 90.9, 0.0, "mm")

            assert detect_scan_polarization_mode(scan) == "nr"
            desc = describe_scan_polarization(scan)
            assert "Unpolarized / NR" in desc
            assert "pol_tr=162.8 mm" in desc
            assert "ana_tr=90.9 mm" in desc

            # Scan Charts
            charts.add_scan(scan)
            assert not charts.combo_spin.isEnabled()
            assert len(charts._current_curves) == 1
            assert charts._current_curves[0].spin is None
            assert charts._current_curves[0].label == "NR (unpolarized)"

            # pySAred .dat export writes single unpolarized file (no _dd/_uu suffix)
            out_dat = tmp_path / "003526 () SFM.dat"
            written = write_pysared_dat(out_dat, charts._current_curves, source_paths=[str(nxs_nr)])
            assert len(written) == 1
            assert "_dd" not in written[0][0].name and "_uu" not in written[0][0].name

            # Detector Image
            det.set_data(reader, scan)
            det.show()
            qtbot.wait(20)
            assert not det.combo_spin_filter.isEnabled()
            assert det.combo_spin_filter.currentData() == "all"
            assert "NR (unpolarized)" in det.lbl_frame_info.text()

            # 2D Map
            off.set_data(scan)
            off._request_compute()
            _wait_offspec(qtbot, off)
            assert not off.combo_spin.isEnabled()
            assert off.combo_spin.currentData() == "all"
            assert off._th_geom is not None
            assert "NR" in off._describe_frame(0)

            # Metadata & Sidebar
            meta.set_data(scan)
            assert "Unpolarized / NR" in meta.lbl_exp_details.text()
            sidebar._update_info_card(scan)
            assert "NR (unpolarized)" in sidebar.lbl_info_desc.text()
    finally:
        off.shutdown()


def test_real_003526_unpolarized_nr_scan_if_present():
    """Verify real SuperADAM unpolarized NR scan 003526.nxs when present locally."""
    from pySAview.core.reduction.polarization import (
        describe_scan_polarization,
        detect_scan_polarization_mode,
    )

    candidates = [
        Path(__file__).resolve().parents[1] / "example_data" / "003526.nxs",
        Path(r"C:\Users\robhu413\Documents\Python Scripts\PNR_2026\pySAview\pySAview\example_data\003526.nxs"),
    ]
    nxs_path = next((p for p in candidates if p.is_file()), None)
    if nxs_path is None:
        pytest.skip("Optional real unpolarized scan 003526.nxs not present")
    with NexusReader(nxs_path) as reader:
        scan = reader.parse_scan()
        assert detect_scan_polarization_mode(scan) == "nr"
        desc = describe_scan_polarization(scan)
        assert "Unpolarized / NR" in desc
        assert "pol_tr=162.8 mm" in desc
