"""Comprehensive tests for self-contained .pysaview.h5 sessions and root_group support."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pytest

from pySAview.core.angle_calibration import AngleCalibration, calibrate
from pySAview.core.models import ScanVariable
from pySAview.core.nexus_reader import NexusReader
from pySAview.core.off_specular import (
    DETECTOR_PATH,
    _supports_parallel_gzip,
    compute_off_specular_map,
)
from pySAview.core.pysared_reader import load_pysared_scan
from pySAview.core.reduction.pysared import ReductionParams
from pySAview.core.roi_record import ROIRecord
from pySAview.core.session_file import (
    SESSION_EXTENSION,
    SESSION_FORMAT,
    SESSION_VERSION,
    SessionPayload,
    is_session_path,
    load_session,
    save_session,
)

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "example_data"
EXAMPLE_5572 = EXAMPLE_DIR / "005572.nxs"
EXAMPLE_5594 = EXAMPLE_DIR / "005594.nxs"
EXAMPLE_5560_UU = EXAMPLE_DIR / "005560_uu () SFM.dat"
EXAMPLE_5560_DD = EXAMPLE_DIR / "005560_dd () SFM.dat"
EXAMPLE_5560_SUMMARY = EXAMPLE_DIR / "005560_SFM_Data_reduction_summary.txt"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_example_raw(dest_dir: Path, name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / name
    shutil.copy2(EXAMPLE_DIR / name, dst)
    return dst


def _copy_example_5560(dest_dir: Path) -> tuple[list[Path], Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dats = []
    for src in (EXAMPLE_5560_UU, EXAMPLE_5560_DD):
        dst = dest_dir / src.name
        shutil.copy2(src, dst)
        dats.append(dst)
    summary = dest_dir / EXAMPLE_5560_SUMMARY.name
    shutil.copy2(EXAMPLE_5560_SUMMARY, summary)
    return dats, summary


def test_is_session_path_detection(tmp_path: Path):
    assert SESSION_EXTENSION == ".pysaview.h5"
    assert is_session_path(tmp_path / "new_study.pysaview.h5") is True
    assert is_session_path(tmp_path / "STUDY.PYSAVIEW.H5") is True
    assert is_session_path(tmp_path / ".pysaview.h5") is False
    assert is_session_path(EXAMPLE_5572) is False
    assert is_session_path(EXAMPLE_5560_UU) is False
    assert is_session_path(EXAMPLE_5560_SUMMARY) is False
    assert is_session_path(tmp_path / "nonexistent.h5") is False

    # Plain .h5 without session attribute is NOT a session
    plain_h5 = tmp_path / "plain.h5"
    with h5py.File(plain_h5, "w") as handle:
        handle.create_dataset("data", data=np.arange(5))
    assert is_session_path(plain_h5) is False

    # .h5 with pysaview_session_version IS detected as a session
    renamed_h5 = tmp_path / "renamed_session.h5"
    with h5py.File(renamed_h5, "w") as handle:
        handle.attrs["pysaview_session_version"] = SESSION_VERSION
        handle.attrs["format"] = SESSION_FORMAT
    assert is_session_path(renamed_h5) is True


def test_nexus_reader_and_off_specular_root_group_parity(tmp_path: Path):
    """NexusReader and compute_off_specular_map read embedded /scans/scan_000/nexus identically to root '/'."""
    with NexusReader(EXAMPLE_5572) as orig_reader:
        orig_scan = orig_reader.parse_scan()
        orig_root_children = orig_reader.list_children("/")
        orig_entry_children = orig_reader.list_children("/entry0")
        orig_datascan_children = orig_reader.list_children("/entry0/data_scan")
        orig_det_node = orig_reader.get_node_info("/entry0/SUPERADAM/Detector1")
        orig_entry_attrs = orig_reader.get_attributes("/entry0")
        orig_root_attrs = orig_reader.get_attributes("/")
        orig_prev_title = orig_reader.read_preview("/entry0/title")
        orig_prev_vars = orig_reader.read_preview("/entry0/data_scan/scanned_variables/data")
        orig_prev_det = orig_reader.read_preview("/entry0/data_scan/detector_data/data")
        orig_frame0 = orig_reader.read_detector_frame(0)
        orig_frame150 = orig_reader.read_detector_frame(150)
        orig_roi = orig_reader.get_detector_roi()
        orig_slits = orig_reader.get_virtual_slit_widths()
        orig_map = compute_off_specular_map(orig_reader.file[DETECTOR_PATH], (300, 700))

        session_path = tmp_path / "single.pysaview.h5"
        save_session(
            session_path,
            [orig_scan],
            checked_keys=[orig_scan.file_path],
            active_key=orig_scan.file_path,
            view_state={"tab": 1},
            readers={orig_scan.file_path: orig_reader},
        )

    root_group = "/scans/scan_000/nexus"
    with NexusReader(session_path, root_group=root_group) as sub_reader:
        assert sub_reader.file.mode == "r"
        assert sub_reader.root_group == root_group

        # Logical '/' hierarchy matches original NeXus tree identically
        assert sub_reader.list_children("/") == orig_root_children
        assert sub_reader.list_children("/entry0") == orig_entry_children
        assert sub_reader.list_children("/entry0/data_scan") == orig_datascan_children
        assert sub_reader.get_node_info("/entry0/SUPERADAM/Detector1") == orig_det_node
        assert sub_reader.get_attributes("/entry0") == orig_entry_attrs
        assert sub_reader.get_attributes("/") == orig_root_attrs

        # Previews keep logical paths and identical contents
        sub_prev_title = sub_reader.read_preview("/entry0/title")
        assert sub_prev_title.path == "/entry0/title"
        assert sub_prev_title.text == orig_prev_title.text

        sub_prev_vars = sub_reader.read_preview("/entry0/data_scan/scanned_variables/data")
        assert sub_prev_vars.path == "/entry0/data_scan/scanned_variables/data"
        np.testing.assert_array_equal(sub_prev_vars.data, orig_prev_vars.data)

        sub_prev_det = sub_reader.read_preview("/entry0/data_scan/detector_data/data")
        assert sub_prev_det.path == "/entry0/data_scan/detector_data/data"
        assert sub_prev_det.truncated is True
        np.testing.assert_array_equal(sub_prev_det.data, orig_prev_det.data)

        # Detector reads, ROI, virtual slits, and parallel gzip chunk preservation
        assert _supports_parallel_gzip(sub_reader._get_detector_dataset()) is True
        np.testing.assert_array_equal(sub_reader.read_detector_frame(0), orig_frame0)
        np.testing.assert_array_equal(sub_reader.read_detector_frame(150), orig_frame150)
        assert sub_reader.get_detector_roi() == orig_roi
        assert sub_reader.get_virtual_slit_widths() == orig_slits

        sub_scan = sub_reader.parse_scan()
        assert sub_scan.nexus_root_group == root_group
        assert sub_scan.nexus_source_path == str(session_path)
        assert sub_scan.metadata == orig_scan.metadata
        assert sub_scan.detector_shape == orig_scan.detector_shape
        assert sub_scan.detector_roi == orig_scan.detector_roi
        assert sub_scan.slit_defaults == orig_scan.slit_defaults
        assert set(sub_scan.variables.keys()) == set(orig_scan.variables.keys())
        np.testing.assert_array_equal(
            sub_scan.variables["ROI_Counts"].data, orig_scan.variables["ROI_Counts"].data
        )
        np.testing.assert_array_equal(sub_scan.written_frames, orig_scan.written_frames)

        # compute_y_integrated_map and compute_off_specular_map(..., root_group=...)
        via_reader = sub_reader.compute_y_integrated_map((300, 700))
        assert via_reader is not None
        assert via_reader.root_group == root_group
        np.testing.assert_array_equal(via_reader.counts, orig_map.counts)

        via_file = compute_off_specular_map(sub_reader.file, (300, 700), root_group=root_group)
        assert via_file.root_group == root_group
        np.testing.assert_array_equal(via_file.counts, orig_map.counts)

    via_path = compute_off_specular_map(session_path, (300, 700), root_group=root_group)
    assert via_path.root_group == root_group
    assert via_path.source_path == str(session_path)
    np.testing.assert_array_equal(via_path.counts, orig_map.counts)
    np.testing.assert_array_equal(via_path.written, orig_map.written)

    # Error cases for bad root_group
    with pytest.raises(KeyError):
        NexusReader(session_path, root_group="/scans/does_not_exist/nexus")
    with pytest.raises(ValueError):
        NexusReader(session_path, root_group="/scans/../entry0")
    with pytest.raises(KeyError):
        compute_off_specular_map(session_path, (300, 700), root_group="/scans/missing/nexus")


def test_full_session_roundtrip_with_zero_external_files(tmp_path: Path):
    """Save mixed raw (fixed + tracked ROI, direct_beam + pysared cal) & reduced scans,
    delete ALL original source files, move the .pysaview.h5 file, and reload identically."""
    raw_dir = tmp_path / "raw_experiment"
    p5572 = _copy_example_raw(raw_dir, "005572.nxs")
    p5594 = _copy_example_raw(raw_dir, "005594.nxs")
    dats_5560, sum_5560 = _copy_example_5560(raw_dir)

    raw_hashes = {
        p: _sha256(p) for p in (p5572, p5594, *dats_5560, sum_5560)
    }

    r5572 = NexusReader(p5572)
    r5594 = NexusReader(p5594)
    try:
        scan0 = r5572.parse_scan()
        scan1 = r5594.parse_scan()
        scan2 = load_pysared_scan(dats_5560, summary_path=sum_5560, opened_via_summary=True)

        # --- Configure Scan 0: fixed ROI, custom BKG ROI, all ReductionParams, direct_beam calibration ---
        scan0.display_name = "005572_custom_label"
        fixed_roi = (356.0, 380.0, 300.0, 700.0)
        fixed_counts = r5572.compute_full_scan_roi(fixed_roi)
        assert fixed_counts is not None
        scan0.working_detector_roi = fixed_roi
        scan0.working_roi_record = ROIRecord(
            mode="fixed",
            detector_shape=(scan0.detector_shape[2], scan0.detector_shape[1]),
            frame_count=scan0.detector_shape[0],
            bounds=(fixed_roi,),
            source_path=scan0.file_path,
        )
        scan0.variables["ROI_Counts"] = ScanVariable(
            index=scan0.variables["ROI_Counts"].index,
            name="ROI_Counts",
            label="User ROI",
            unit="counts",
            property="Integrated ROI",
            axis=0,
            is_scanned=False,
            data=fixed_counts,
        )
        bkg_roi = (410.0, 440.0, 310.0, 690.0)
        bkg_counts = r5572.compute_full_scan_roi(bkg_roi)
        assert bkg_counts is not None
        scan0.working_bkg_counts = bkg_counts
        scan0.reduction_params = ReductionParams(
            theta_offset_deg=-0.015,
            wavelength_resolution=0.0045,
            distance_s1_mm=2280.0,
            distance_s2_mm=295.0,
            subtract_background=True,
            bkg_x_bounds=(410.0, 440.0),
            bkg_roi_bounds=bkg_roi,
            bkg_skip_qz=0.02,
            curvature_rad=0.012,
            overillumination=True,
            sample_length_mm=18.5,
            show_overillumination_curve=True,
            use_scale_factor=True,
            scale_factor=12.5,
            resolution_mode="sared",
            include_resolution=True,
            skip_left=2,
            skip_right=3,
            remove_zeros=True,
        )
        omap0 = compute_off_specular_map(r5572.file[DETECTOR_PATH], (300, 700))
        roi_x0 = np.tile(np.array([fixed_roi[0], fixed_roi[1]]), (omap0.n_frames, 1))
        cal0 = calibrate(
            omap0.counts,
            scan0.variables["tth"].data,
            roi_x0,
            y_rows=(300, 700),
            written=omap0.written,
        )
        assert cal0.mode == "transmitted_beam" and cal0.fit is not None
        scan0.angle_calibration = cal0

        frame0_5572 = r5572.read_detector_frame(0)
        frame100_5572 = r5572.read_detector_frame(100)
        hier_root_5572 = r5572.list_children("/")
        hier_entry_5572 = r5572.list_children("/entry0")
        prev_title_5572 = r5572.read_preview("/entry0/title")

        # --- Configure Scan 1: tracked ROI, independent ReductionParams, pysared calibration ---
        fit_res = r5594.auto_fit_detector_rois(skip_first_n=6)
        assert fit_res is not None
        tracked_rois, tracked_counts = fit_res
        scan1.working_detector_roi = tracked_rois[0]
        scan1.working_roi_record = ROIRecord(
            mode="tracked",
            detector_shape=(scan1.detector_shape[2], scan1.detector_shape[1]),
            frame_count=scan1.detector_shape[0],
            bounds=tuple(tuple(float(v) for v in box) for box in tracked_rois),
            source_path=scan1.file_path,
        )
        scan1.variables["ROI_Counts"] = ScanVariable(
            index=scan1.variables["ROI_Counts"].index,
            name="ROI_Counts",
            label="User ROI",
            unit="counts",
            property="Integrated ROI",
            axis=0,
            is_scanned=False,
            data=tracked_counts,
        )
        scan1.reduction_params = ReductionParams(
            theta_offset_deg=0.008,
            subtract_background=False,
            overillumination=False,
            use_scale_factor=False,
            skip_left=1,
            skip_right=0,
            remove_zeros=False,
        )
        cal1 = AngleCalibration.from_pysared(
            distance_mm=2450.0,
            x0=369.5,
            sign=-1,
            detector_width_mm=300.0,
            nx=1024,
            x0_source="manual",
            fit_y_rows=(285, 743),
        )
        scan1.angle_calibration = cal1
        frame0_5594 = r5594.read_detector_frame(0)

        view_state = {
            "active_tab": 1,
            "charts": {
                "x_axis": "Qz",
                "y_axis": "ROI_Counts",
                "norm": "monitor",
                "log_y": True,
                "shade_range": [0.35, 0.90],
                "symbol_mode": "spin",
            },
            "detector": {"colormap": "viridis", "log_scale": True, "lock_levels": False},
            "offspec": {"colormap": "viridis", "axes": "q", "smooth": False},
        }

        session_dir = tmp_path / "sessions"
        session_dir.mkdir()
        session_path = session_dir / "experiment_archive.pysaview.h5"

        saved_path = save_session(
            session_path,
            [scan0, scan1, scan2],
            checked_keys=[scan0.file_path, scan2.file_path],
            active_key=scan1.file_path,
            view_state=view_state,
            readers={scan0.file_path: r5572, scan1.file_path: r5594},
            source_paths=[p5572, p5594, *dats_5560, sum_5560],
            original_import_folder=str(raw_dir),
        )
        assert saved_path == session_path.resolve()
        assert is_session_path(saved_path)

        # Verify source files were NEVER modified
        for p, digest in raw_hashes.items():
            assert _sha256(p) == digest

        # Verify compressed storage size (zero re-compression; nowhere near uncompressed frames)
        combined_raw_nxs_bytes = p5572.stat().st_size + p5594.stat().st_size
        assert saved_path.stat().st_size < combined_raw_nxs_bytes * 1.25
    finally:
        r5572.close()
        r5594.close()

    # Delete EVERY external source file and move the session archive elsewhere!
    shutil.rmtree(raw_dir)
    assert not raw_dir.exists()
    moved_dir = tmp_path / "colleague_machine"
    moved_dir.mkdir()
    moved_session = moved_dir / "shared_study.pysaview.h5"
    shutil.move(str(session_path), str(moved_session))

    payload = load_session(moved_session)
    try:
        assert isinstance(payload, SessionPayload)
        assert len(payload.scans) == 3
        assert payload.checked_keys == [scan0.file_path, scan2.file_path]
        assert payload.active_key == scan1.file_path
        assert payload.view_state == view_state
        assert payload.original_import_folder == str(raw_dir)
        assert payload.session_path == str(moved_session.resolve())

        s0, s1, s2 = payload.scans
        assert len({s0.file_path, s1.file_path, s2.file_path}) == 3

        # --- Verify Scan 0 (raw + fixed ROI + full ReductionParams + transmitted_beam cal) ---
        assert s0.is_reduced is False
        assert s0.display_name == "005572_custom_label"
        assert s0.detector_roi == scan0.detector_roi  # original file ROI preserved!
        assert s0.working_detector_roi == fixed_roi
        assert s0.working_roi_record == scan0.working_roi_record
        assert s0.working_roi_record is not None
        s0.working_roi_record.validate_scan(s0.detector_shape, s0.file_path)
        np.testing.assert_array_equal(s0.variables["ROI_Counts"].data, fixed_counts)
        np.testing.assert_array_equal(s0.working_bkg_counts, bkg_counts)
        assert s0.reduction_params == scan0.reduction_params
        assert s0.angle_calibration is not None
        assert s0.angle_calibration.mode == "transmitted_beam"
        assert s0.angle_calibration.deg_per_pixel == pytest.approx(cal0.deg_per_pixel)
        assert s0.angle_calibration.x0 == pytest.approx(cal0.x0)
        assert s0.angle_calibration.sign == cal0.sign
        assert s0.angle_calibration.fit_y_rows == cal0.fit_y_rows
        assert s0.angle_calibration.fit is not None
        assert s0.angle_calibration.fit.slope_px_per_deg == pytest.approx(cal0.fit.slope_px_per_deg)
        assert s0.angle_calibration.fit.intercept_px == pytest.approx(cal0.fit.intercept_px)
        assert s0.angle_calibration.fit.rms_px == pytest.approx(cal0.fit.rms_px)
        np.testing.assert_array_equal(s0.angle_calibration.fit.frames, cal0.fit.frames)
        np.testing.assert_allclose(s0.angle_calibration.fit.positions_px, cal0.fit.positions_px)
        np.testing.assert_allclose(s0.angle_calibration.fit.tth, cal0.fit.tth)
        assert s0.angle_calibration.fit.excluded_low_tth == cal0.fit.excluded_low_tth
        assert s0.angle_calibration.fit.excluded_edge == cal0.fit.excluded_edge
        assert s0.angle_calibration.fit.detected_edge_px == cal0.fit.detected_edge_px

        # Detector frame, File Hierarchy, and 2D Map work directly from moved .pysaview.h5
        reader0 = payload.readers[s0.file_path]
        assert reader0.file.mode == "r"
        np.testing.assert_array_equal(reader0.read_detector_frame(0), frame0_5572)
        np.testing.assert_array_equal(reader0.read_detector_frame(100), frame100_5572)
        assert reader0.list_children("/") == hier_root_5572
        assert reader0.list_children("/entry0") == hier_entry_5572
        assert reader0.read_preview("/entry0/title").text == prev_title_5572.text

        reloaded_omap0 = compute_off_specular_map(
            s0.hdf5_backing_path, (300, 700), root_group=s0.nexus_root_group
        )
        np.testing.assert_array_equal(reloaded_omap0.counts, omap0.counts)

        # --- Verify Scan 1 (raw + tracked ROI + independent ReductionParams + pysared cal) ---
        assert s1.is_reduced is False
        assert s1.working_roi_record is not None
        assert s1.working_roi_record.mode == "tracked"
        assert len(s1.working_roi_record.bounds) == 488
        assert s1.working_roi_record.bounds == scan1.working_roi_record.bounds
        # Tracked ROI validates cleanly on its own scan even after raw files were deleted!
        s1.working_roi_record.validate_scan(s1.detector_shape, s1.file_path)
        # Per-scan isolation: tracked ROI still refuses application to Scan 0!
        with pytest.raises(ValueError):
            s1.working_roi_record.validate_scan(s0.detector_shape, s0.file_path)
        np.testing.assert_array_equal(s1.variables["ROI_Counts"].data, tracked_counts)
        assert s1.reduction_params == scan1.reduction_params
        assert s1.reduction_params != s0.reduction_params
        assert s1.angle_calibration == cal1
        np.testing.assert_array_equal(payload.readers[s1.file_path].read_detector_frame(0), frame0_5594)

        # --- Verify Scan 2 (pre-reduced pySAred 005560) ---
        assert s2.is_reduced is True
        assert s2.file_path not in payload.readers
        assert s2.display_name == scan2.display_name
        assert s2.metadata == scan2.metadata
        assert s2.reduced_info is not None and scan2.reduced_info is not None
        assert s2.reduced_info.base_name == scan2.reduced_info.base_name
        assert s2.reduced_info.mode == scan2.reduced_info.mode
        assert s2.reduced_info.angle_mode == scan2.reduced_info.angle_mode
        assert s2.reduced_info.wavelength == pytest.approx(scan2.reduced_info.wavelength)
        assert s2.reduced_info.summary == scan2.reduced_info.summary
        assert list(s2.reduced_info.channels.keys()) == ["uu", "dd"]
        for ch_key in ("uu", "dd"):
            c_new = s2.reduced_info.channels[ch_key]
            c_old = scan2.reduced_info.channels[ch_key]
            assert c_new.channel == c_old.channel
            assert c_new.angle_mode == c_old.angle_mode
            assert c_new.source_path == c_old.source_path
            np.testing.assert_array_equal(c_new.angle, c_old.angle)
            np.testing.assert_array_equal(c_new.intensity, c_old.intensity)
            np.testing.assert_array_equal(c_new.uncertainty, c_old.uncertainty)
            np.testing.assert_array_equal(c_new.resolution, c_old.resolution)
            np.testing.assert_array_equal(c_new.qz, c_old.qz)
            np.testing.assert_array_equal(c_new.theta_deg, c_old.theta_deg)
        for var_name in ("Qz", "th", "Reflectivity", "Resolution", "Flipper1"):
            np.testing.assert_array_equal(s2.variables[var_name].data, scan2.variables[var_name].data)
        np.testing.assert_array_equal(
            s2.variables["Reflectivity"].variance, scan2.variables["Reflectivity"].variance
        )
    finally:
        payload.close_readers()


def test_reduced_4ch_and_no_summary_roundtrip(tmp_path: Path):
    """4-channel reduced scan (Degrees, no resolution) and unpolarized summary-less .dat reload identically."""
    src_dir = tmp_path / "reduced_src"
    src_dir.mkdir()

    # 4-channel Degrees dataset without resolution column
    dats_4ch: list[Path] = []
    th = np.linspace(0.25, 1.75, 12)
    for idx, ch in enumerate(("uu", "ud", "dd", "du")):
        p = src_dir / f"007001_{ch} () SFM.dat"
        lines = [f"{t:.6f} {(idx + 1) * 1e-2 * np.exp(-t):.8e} {1e-4:.8e}" for t in th]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        dats_4ch.append(p)
    scan_4ch = load_pysared_scan(dats_4ch, fallback_wavelength=5.21)

    # Single unpolarized .dat without summary
    p_nr = src_dir / "plain_curve.dat"
    p_nr.write_text("0.01 1.0 0.02\n0.02 0.5 0.01\n0.03 0.1 0.005\n", encoding="utf-8")
    scan_nr = load_pysared_scan([p_nr])

    session_path = tmp_path / "reduced_only.pysaview.h5"
    save_session(
        session_path,
        [scan_4ch, scan_nr],
        checked_keys=[scan_4ch.file_path, scan_nr.file_path],
        active_key=scan_4ch.file_path,
        view_state={},
    )
    shutil.rmtree(src_dir)

    payload = load_session(session_path)
    try:
        assert len(payload.scans) == 2
        s4, snr = payload.scans
        assert list(s4.reduced_info.channels.keys()) == ["uu", "ud", "dd", "du"]
        assert s4.reduced_info.summary is None
        assert "Flipper1" in s4.variables and "Flipper2" in s4.variables
        np.testing.assert_array_equal(s4.variables["Flipper2"].data, scan_4ch.variables["Flipper2"].data)
        assert s4.reduced_info.channels["uu"].resolution is None

        assert snr.reduced_info.summary is None
        assert list(snr.reduced_info.channels.keys()) == [""]
        assert snr.reduced_info.channels[""].channel is None
        np.testing.assert_array_equal(
            snr.variables["Reflectivity"].data, scan_nr.variables["Reflectivity"].data
        )
    finally:
        payload.close_readers()


def test_atomic_overwrite_open_session_in_place_and_rollback_on_error(tmp_path: Path):
    """Overwriting an open .pysaview.h5 works atomically on Windows and preserves open readers."""
    raw_dir = tmp_path / "raw"
    p5572 = _copy_example_raw(raw_dir, "005572.nxs")
    dats_5560, sum_5560 = _copy_example_5560(raw_dir)

    with NexusReader(p5572) as r0:
        s0 = r0.parse_scan()
        expected_frame0 = r0.read_detector_frame(0)
        s1 = load_pysared_scan(dats_5560, summary_path=sum_5560, opened_via_summary=True)
        session_path = tmp_path / "live.pysaview.h5"
        save_session(
            session_path,
            [s0, s1],
            checked_keys=[s0.file_path],
            active_key=s0.file_path,
            view_state={"version_tag": "v1"},
            readers={s0.file_path: r0},
        )

    # Delete original raw files; only live.pysaview.h5 remains
    shutil.rmtree(raw_dir)

    # Open session read-only and keep handles open while saving in-place!
    payload = load_session(session_path)
    try:
        orig_reader = payload.readers[payload.scans[0].file_path]
        assert orig_reader.file.mode == "r"

        # Mutate in-memory state and reorder scans ([reduced, raw]) so raw moves scan_000 -> scan_001
        payload.scans[0].reduction_params.theta_offset_deg = 0.042
        payload.scans[0].reduction_params.use_scale_factor = True
        payload.scans[0].reduction_params.scale_factor = 7.25
        reordered = [payload.scans[1], payload.scans[0]]

        save_session(
            session_path,
            reordered,
            checked_keys=[reordered[0].file_path, reordered[1].file_path],
            active_key=reordered[0].file_path,
            view_state={"version_tag": "v2"},
            readers=payload.readers,
            source_paths=[session_path],  # even if caller passes open session path
        )

        # No leftover temp files in directory
        assert not list(tmp_path.glob("*.tmp.h5"))

        # Existing NexusReader instance was seamlessly reopened at its new root_group!
        assert orig_reader.file.mode == "r"
        assert orig_reader.root_group == "/scans/scan_001/nexus"
        np.testing.assert_array_equal(orig_reader.read_detector_frame(0), expected_frame0)
        assert reordered[1].nexus_root_group == "/scans/scan_001/nexus"

        # Failed save (NaN in view_state) must leave existing session intact and clean up temps
        digest_before_fail = _sha256(session_path)
        with pytest.raises(ValueError):
            save_session(
                session_path,
                reordered,
                checked_keys=[],
                active_key=None,
                view_state={"bad": float("nan")},
                readers=payload.readers,
            )
        assert _sha256(session_path) == digest_before_fail
        assert not list(tmp_path.glob("*.tmp.h5"))
    finally:
        payload.close_readers()

    # Fresh reload confirms updated v2 state and reordered scans
    reloaded = load_session(session_path)
    try:
        assert reloaded.view_state == {"version_tag": "v2"}
        assert reloaded.scans[0].is_reduced is True
        assert reloaded.scans[1].is_reduced is False
        assert reloaded.scans[1].reduction_params.theta_offset_deg == pytest.approx(0.042)
        assert reloaded.scans[1].reduction_params.scale_factor == pytest.approx(7.25)
        assert reloaded.active_key == reloaded.scans[0].file_path
        assert len(reloaded.checked_keys) == 2
        np.testing.assert_array_equal(
            reloaded.readers[reloaded.scans[1].file_path].read_detector_frame(0),
            expected_frame0,
        )
        # Also verify saving with readers=None (using scan.hdf5_backing_path) to a new archive
        copy_session = tmp_path / "copy_without_readers.pysaview.h5"
        save_session(
            copy_session,
            reloaded.scans,
            checked_keys=reloaded.checked_keys,
            active_key=reloaded.active_key,
            view_state={"version_tag": "v3"},
            readers=None,
        )
    finally:
        reloaded.close_readers()

    reloaded_copy = load_session(copy_session)
    try:
        assert reloaded_copy.view_state == {"version_tag": "v3"}
        np.testing.assert_array_equal(
            reloaded_copy.readers[reloaded_copy.scans[1].file_path].read_detector_frame(0),
            expected_frame0,
        )
    finally:
        reloaded_copy.close_readers()


def test_save_session_refuses_overwriting_raw_measurement_files(tmp_path: Path):
    raw_dir = tmp_path / "sources"
    p5572 = _copy_example_raw(raw_dir, "005572.nxs")
    dats_5560, sum_5560 = _copy_example_5560(raw_dir)
    hashes = {p: _sha256(p) for p in (p5572, *dats_5560, sum_5560)}

    # Also create a hardlink named .pysaview.h5 pointing to p5572 AND a renamed raw .nxs
    hardlink_alias = tmp_path / "hardlink.pysaview.h5"
    hardlink_alias.hardlink_to(p5572)
    disguised_nxs = tmp_path / "disguised.pysaview.h5"
    shutil.copy2(p5572, disguised_nxs)
    disguised_hash = _sha256(disguised_nxs)

    with NexusReader(p5572) as r0:
        s0 = r0.parse_scan()
        s1 = load_pysared_scan(dats_5560, summary_path=sum_5560, opened_via_summary=True)
        all_sources = [p5572, *dats_5560, sum_5560]

        for forbidden in (
            p5572,
            dats_5560[0],
            sum_5560,
            tmp_path / "other.nxs",
            tmp_path / "plain.h5",
            tmp_path / "plain.hdf5",
            tmp_path / "wrong.json",
            hardlink_alias,
            disguised_nxs,
        ):
            with pytest.raises(ValueError):
                save_session(
                    forbidden,
                    [s0, s1],
                    checked_keys=[],
                    active_key=None,
                    view_state={},
                    readers={s0.file_path: r0},
                    source_paths=all_sources,
                )

    for p, digest in hashes.items():
        assert _sha256(p) == digest
    assert _sha256(disguised_nxs) == disguised_hash


def test_load_session_errors_empty_session_and_recompute_roi_fallback(tmp_path: Path):
    # Empty session round-trip
    empty_path = tmp_path / "empty.pysaview.h5"
    save_session(empty_path, [], checked_keys=[], active_key=None, view_state={"theme": "light"})
    empty_payload = load_session(empty_path)
    assert empty_payload.scans == []
    assert empty_payload.readers == {}
    assert empty_payload.checked_keys == []
    assert empty_payload.active_key is None
    assert empty_payload.view_state == {"theme": "light"}

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_session(tmp_path / "does_not_exist.pysaview.h5")

    # Non-HDF5 file
    not_h5 = tmp_path / "junk.pysaview.h5"
    not_h5.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(ValueError):
        load_session(not_h5)

    # Regular NeXus file is not a session
    with pytest.raises(ValueError):
        load_session(EXAMPLE_5572)

    # Unsupported future session version
    future = tmp_path / "future.pysaview.h5"
    with h5py.File(future, "w") as handle:
        handle.attrs["pysaview_session_version"] = 99
        handle.attrs["format"] = SESSION_FORMAT
    with pytest.raises(ValueError, match="Unsupported"):
        load_session(future)

    # Recompute fallback when working_roi_counts dataset is omitted
    with NexusReader(EXAMPLE_5572) as r0:
        s0 = r0.parse_scan()
        custom_roi = (358.0, 378.0, 310.0, 690.0)
        expected = r0.compute_full_scan_roi(custom_roi)
        s0.working_detector_roi = custom_roi
        s0.working_roi_record = ROIRecord(
            mode="fixed",
            detector_shape=(1024, 1024),
            frame_count=302,
            bounds=(custom_roi,),
            source_path=s0.file_path,
        )
        recomp_path = tmp_path / "recomp.pysaview.h5"
        save_session(recomp_path, [s0], readers={s0.file_path: r0})
    with h5py.File(recomp_path, "r+") as handle:
        if "working_roi_counts" in handle["/scans/scan_000"]:
            del handle["/scans/scan_000/working_roi_counts"]
    reloaded = load_session(recomp_path)
    try:
        np.testing.assert_array_equal(reloaded.scans[0].variables["ROI_Counts"].data, expected)
    finally:
        reloaded.close_readers()


def test_legacy_direct_beam_session_loads_as_transmitted_beam(tmp_path):
    """Sessions written with legacy mode='direct_beam' reload seamlessly as mode='transmitted_beam'."""
    with NexusReader(EXAMPLE_5572) as r0:
        scan0 = r0.parse_scan()
        omap0 = compute_off_specular_map(r0.file[DETECTOR_PATH], (300, 700))
        roi_x0 = np.tile(np.array([355.0, 385.0]), (omap0.n_frames, 1))
        scan0.angle_calibration = calibrate(
            omap0.counts,
            scan0.variables["tth"].data,
            roi_x0,
            y_rows=(300, 700),
            written=omap0.written,
        )
        sess_path = tmp_path / "legacy_mode.pysaview.h5"
        save_session(sess_path, [scan0], readers={scan0.file_path: r0})

    # Rewrite scan_000 meta_json in-place to simulate a legacy session file.
    with h5py.File(sess_path, "r+") as handle:
        raw_json = handle["/scans/scan_000/meta_json"][()]
        text = raw_json.decode("utf-8") if isinstance(raw_json, bytes) else str(raw_json)
        meta_payload = json.loads(text)
        meta_payload["angle_calibration"]["mode"] = "direct_beam"
        meta_payload["angle_calibration"]["deg_per_pixel_source"] = "direct-beam fit"
        del handle["/scans/scan_000/meta_json"]
        handle.create_dataset(
            "/scans/scan_000/meta_json",
            data=json.dumps(meta_payload),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    reloaded = load_session(sess_path)
    try:
        cal = reloaded.scans[0].angle_calibration
        assert cal is not None
        assert cal.mode == "transmitted_beam"
        assert cal.deg_per_pixel_source == "transmitted-beam fit"
        assert cal.fit is not None
    finally:
        reloaded.close_readers()
