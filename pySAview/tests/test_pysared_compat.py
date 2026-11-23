"""Comprehensive tests for pySAred / pySAred_EH reduced data reading, 4-channel compatibility, and export parity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from pySAview.core.curve_colors import spin_palette
from pySAview.core.export_tables import write_pysared_dat, write_pysared_summary
from pySAview.core.models import ScanData, ScanMetadata, ScanVariable
from pySAview.core.pysared_reader import (
    group_input_paths,
    is_pysared_dat_path,
    is_pysared_summary_path,
    load_pysared_scan,
    parse_pysared_dat_filename,
    parse_pysared_summary,
    read_pysared_dat,
)
from pySAview.core.reduction.curvature import apply_curvature_by_spin
from pySAview.core.reduction.polarization import (
    canonical_pol_tag,
    has_four_channel_flippers,
    split_indices_by_flipper,
)
from pySAview.core.scan_calculations import PlottedCurve, split_by_flipper
from pySAview.core.waterfall import waterfall_order
from pySAview.ui.main_window import MainWindow
from pySAview.ui.preferences import save_preferences

EXAMPLE_DIR = Path(__file__).resolve().parent.parent / "example_data"
EXAMPLE_5560_UU = EXAMPLE_DIR / "005560_uu () SFM.dat"
EXAMPLE_5560_DD = EXAMPLE_DIR / "005560_dd () SFM.dat"
EXAMPLE_5560_SUMMARY = EXAMPLE_DIR / "005560_SFM_Data_reduction_summary.txt"
EXAMPLE_5572 = EXAMPLE_DIR / "005572.nxs"
EXAMPLE_5594 = EXAMPLE_DIR / "005594.nxs"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_4ch_pysared_dataset(
    folder: Path,
    base: str = "006000",
    *,
    angle_mode: str = "Qz",
    wavelength: float = 5.183,
    include_resolution: bool = True,
    order: tuple[str, ...] = ("uu", "ud", "dd", "du"),
    unequal_lengths: bool = False,
) -> tuple[list[Path], Path]:
    """Create a realistic 4-channel pySAred_EH SFM dataset (.dat files + summary .txt)."""
    dat_paths: list[Path] = []
    out_lines_for_summary: list[str] = []
    lengths = {"uu": 20, "ud": 16, "dd": 20, "du": 14} if unequal_lengths else {ch: 20 for ch in order}
    scales = {"uu": 1.0, "dd": 0.7, "ud": 0.05, "du": 0.04}

    for ch in order:
        n = lengths[ch]
        th = np.linspace(0.2, 2.0, n)
        if angle_mode == "Qz":
            ang = (4.0 * np.pi / wavelength) * np.sin(np.radians(th))
            res = 0.00015 + 0.001 * ang
        elif angle_mode == "Degrees":
            ang = th
            res = np.full(n, 0.008)
        else:
            ang = np.radians(th)
            res = np.full(n, np.radians(0.008))

        refl = scales[ch] * np.exp(-20.0 * np.linspace(0.0, 0.12, n))
        drefl = 0.02 * refl + 1e-6

        out_path = folder / f"{base}_{ch} () SFM.dat"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            for i in range(n):
                row = f"{round(float(ang[i]), 10)} {float(refl[i])} {float(drefl[i])}"
                if include_resolution:
                    row += f" {float(res[i])}"
                else:
                    row += " "
                fh.write(row + "\n")
        dat_paths.append(out_path)
        # Deliberately record a different remote directory to verify basename resolution!
        out_lines_for_summary.append(f"  C:/moved/original/location/{out_path.name}")

    summary_path = folder / f"{base}_SFM_Data_reduction_summary.txt"
    summary_text = "\n".join([
        "pySAred Data reduction Summary",
        "Generated: 2026-10-20T18:00:00",
        f"Input file: C:/raw/{base}.nxs",
        "Reduction mode: Single File Mode reduction",
        "",
        "Nomad unpacking:",
        "  Mode: 4-state PNR unpacking",
        "  User confirmed: True",
        f"  Component order: {', '.join(order)}",
        "  Raw detector frames: 80",
        "  Nomad total_steps: 20",
        "  Detected components: 4",
        "  Points per component: " + ", ".join(f"{ch}=20" for ch in order),
        "  Monitor source: Monitor1 (monitor)",
        "",
        "Output data files:",
        *out_lines_for_summary,
        "",
        "Instrument and export values:",
        f"  Wavelength: {wavelength}",
        "  Wavelength resolution: 0.004",
        "  Distance S1-sample: 2300",
        "  Distance S2-sample: 290",
        "  Distance sample-detector: 2500",
        "  Full angular offset: 0",
        f"  Export angle: {angle_mode}",
        f"  Add resolution column: {include_resolution}",
        "  Original Sared resolution mode: False",
        "  Remove zero intensities: False",
        "",
        "Corrections:",
        "  Divide by monitor/time: True",
        "  Normalization channel: monitor",
        "  Background subtraction: False",
        "  Overillumination correction: True",
        "  Sample shape: Segment / Rectangle / Square",
        "  Sample length: 20",
        "  Scale factor: 10.5",
        "",
        "ROI settings:",
        "  Main ROI: y_top=280, y_bottom=740, x_left=350, x_right=390",
        "",
        "Slit values:",
        "  s1: 1 (constant, n=20)",
        "  s2: 1 (constant, n=20)",
        "",
        "Skipped/exported points:",
        "  none",
    ]) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")
    return dat_paths, summary_path


@pytest.fixture
def dialogs(monkeypatch):
    answer = {"path": None, "errors": [], "info": []}
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(answer["path"]), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: answer["errors"].append(a))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: answer["info"].append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: answer["errors"].append(a))
    return answer


# ---------------------------------------------------------------------------
# 1. Example pySAred data parsing & grouping (005560)
# ---------------------------------------------------------------------------
def test_parse_example_005560_summary_and_dat_exact_values():
    assert EXAMPLE_5560_UU.is_file()
    assert EXAMPLE_5560_DD.is_file()
    assert EXAMPLE_5560_SUMMARY.is_file()

    assert is_pysared_dat_path(EXAMPLE_5560_UU)
    assert is_pysared_dat_path(EXAMPLE_5560_DD)
    assert is_pysared_summary_path(EXAMPLE_5560_SUMMARY)

    summary = parse_pysared_summary(EXAMPLE_5560_SUMMARY)
    assert summary.wavelength == pytest.approx(5.183)
    assert summary.wavelength_resolution == pytest.approx(0.004)
    assert summary.distance_s1_mm == pytest.approx(2300.0)
    assert summary.distance_s2_mm == pytest.approx(290.0)
    assert summary.distance_sample_detector_mm == pytest.approx(2500.0)
    assert summary.export_angle == "Qz"
    assert summary.add_resolution_column is True
    assert summary.original_sared_resolution is False
    assert summary.component_order == ["uu", "dd"]
    assert summary.raw_detector_frames == 302
    assert summary.nomad_total_steps == 151
    assert summary.corrections["Scale factor"] == "12.25"
    assert "y_top=286" in summary.roi_settings["Main ROI"]
    assert len(summary.output_files) == 2

    # Grouping works identically for [uu, dd], [summary], or all 3 files together
    for selection in (
        [EXAMPLE_5560_UU, EXAMPLE_5560_DD],
        [EXAMPLE_5560_SUMMARY],
        [EXAMPLE_5560_UU, EXAMPLE_5560_DD, EXAMPLE_5560_SUMMARY],
    ):
        specs = group_input_paths(selection)
        assert len(specs) == 1
        kind, grp = specs[0]
        assert kind == "reduced"
        scan = load_pysared_scan(
            grp.dat_paths,
            summary_path=grp.summary_path,
            opened_via_summary=grp.opened_via_summary,
        )
        assert scan.is_reduced is True
        assert scan.has_detector_2d is False
        assert scan.metadata.run_number == 5560
        assert scan.reduced_info is not None
        assert list(scan.reduced_info.channels.keys()) == ["uu", "dd"]
        assert scan.reduced_info.wavelength == pytest.approx(5.183)
        assert scan.reduced_info.angle_mode == "Qz"
        assert len(scan.variables["Reflectivity"].data) == 276

        # Exact numerical parity with raw files
        raw_uu = np.loadtxt(EXAMPLE_5560_UU)
        raw_dd = np.loadtxt(EXAMPLE_5560_DD)
        ch_uu = scan.reduced_info.channels["uu"]
        ch_dd = scan.reduced_info.channels["dd"]
        np.testing.assert_array_equal(ch_uu.qz, raw_uu[:, 0])
        np.testing.assert_array_equal(ch_uu.intensity, raw_uu[:, 1])
        np.testing.assert_array_equal(ch_uu.uncertainty, raw_uu[:, 2])
        np.testing.assert_array_equal(ch_uu.resolution, raw_uu[:, 3])
        np.testing.assert_array_equal(ch_dd.qz, raw_dd[:, 0])
        np.testing.assert_array_equal(ch_dd.intensity, raw_dd[:, 1])
        np.testing.assert_array_equal(ch_dd.uncertainty, raw_dd[:, 2])
        np.testing.assert_array_equal(ch_dd.resolution, raw_dd[:, 3])

        # Derived theta matches Qz = (4*pi/5.183)*sin(th)
        expected_th = np.degrees(np.arcsin(raw_uu[:, 0] * 5.183 / (4.0 * np.pi)))
        np.testing.assert_allclose(ch_uu.theta_deg, expected_th, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. Filename patterns, Batch mode, NR, Degrees/Radians, error handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename,expected_base,expected_ch,expected_db,expected_mode",
    [
        ("005560_uu () SFM.dat", "005560", "uu", "", "SFM"),
        ("005560_dd (005550) SFM.dat", "005560", "dd", "005550", "SFM"),
        ("005560_ud () SFM.dat", "005560", "ud", "", "SFM"),
        ("005560_du (DB1.nxs) SFM.dat", "005560", "du", "DB1.nxs", "SFM"),
        ("005560_psd_uu ().dat", "005560", "uu", "", "Batch"),
        ("005560_psd_du (005550.nxs).dat", "005560", "du", "005550.nxs", "Batch"),
        ("005560_psd ().dat", "005560", None, "", "Batch"),
        ("sample_A_ud.dat", "sample_A", "ud", "", "dat"),
        ("sample_A_u_OFF.dat", "sample_A", "uu", "", "dat"),
        ("sample_A_d_ON.dat", "sample_A", "dd", "", "dat"),
        ("plain_curve.dat", "plain_curve", None, "", "dat"),
    ],
)
def test_parse_pysared_filename_variants(filename, expected_base, expected_ch, expected_db, expected_mode):
    parsed = parse_pysared_dat_filename(filename)
    assert parsed.base_name == expected_base
    assert parsed.channel == expected_ch
    assert parsed.db_tag == expected_db
    assert parsed.mode == expected_mode


def test_rejects_non_reflectivity_and_empty_sentinel_dat_files(tmp_path):
    for bad_name in (
        "005560_monitors_time.dat",
        "005560_uu 2Dmap(Pixel vs. Point).dat",
        "005560_uu points_(Qx, Qz, intens).dat",
    ):
        p = tmp_path / bad_name
        p.write_text("0.1 0.2 0.3\n", encoding="utf-8")
        assert not is_pysared_dat_path(p)
        with pytest.raises(ValueError, match="not a 1D reduced reflectivity"):
            read_pysared_dat(p)

    empty_sentinel = tmp_path / "005560_uu () SFM.dat"
    empty_sentinel.write_text("All points are either zeros or negatives.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid points"):
        read_pysared_dat(empty_sentinel)

    bad_cols = tmp_path / "005561_uu () SFM.dat"
    bad_cols.write_text("0.01 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 3 or 4 numeric columns"):
        read_pysared_dat(bad_cols)

    neg_err = tmp_path / "005562_uu () SFM.dat"
    neg_err.write_text("0.01 1.0 -0.05 0.001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="negative uncertainty"):
        read_pysared_dat(neg_err)


@pytest.mark.parametrize("angle_mode", ["Qz", "Degrees", "Radians"])
def test_4channel_dataset_angle_modes_and_3col_support(tmp_path, angle_mode):
    dats, summary = _write_4ch_pysared_dataset(
        tmp_path,
        base="006100",
        angle_mode=angle_mode,
        wavelength=5.183,
        include_resolution=(angle_mode != "Degrees"),
        order=("uu", "ud", "dd", "du"),
        unequal_lengths=True,
    )
    scan = load_pysared_scan([], summary_path=summary, opened_via_summary=True)
    assert scan.reduced_info is not None
    assert scan.reduced_info.angle_mode == angle_mode
    assert scan.reduced_info.wavelength == pytest.approx(5.183)
    assert list(scan.reduced_info.channels.keys()) == ["uu", "ud", "dd", "du"]
    assert len(scan.reduced_info.channels["uu"].intensity) == 20
    assert len(scan.reduced_info.channels["ud"].intensity) == 16
    assert len(scan.reduced_info.channels["du"].intensity) == 14
    assert "Flipper1" in scan.variables and "Flipper2" in scan.variables
    if angle_mode == "Degrees":
        assert scan.reduced_info.channels["uu"].resolution is None
        assert "Resolution" not in scan.variables
    else:
        assert scan.reduced_info.channels["uu"].resolution is not None
        assert "Resolution" in scan.variables


def test_nr_unpolarized_summary_maps_single_uu_file_to_unpolarized(tmp_path):
    dat = tmp_path / "007001_uu () SFM.dat"
    dat.write_text("0.01 0.9 0.01 0.0002\n0.02 0.2 0.005 0.0002\n", encoding="utf-8")
    summary = tmp_path / "007001_SFM_Data_reduction_summary.txt"
    summary.write_text(
        "\n".join([
            "pySAred Data reduction Summary",
            "Nomad unpacking:",
            "  Mode: No unpacking / NR",
            "  Component order: uu",
            "Output data files:",
            f"  {dat.name}",
            "Instrument and export values:",
            "  Wavelength: 5.21",
            "  Export angle: Qz",
        ]) + "\n",
        encoding="utf-8",
    )
    scan = load_pysared_scan([], summary_path=summary, opened_via_summary=True)
    assert scan.reduced_info is not None
    ch = next(iter(scan.reduced_info.channels.values()))
    assert ch.channel is None
    assert "Flipper1" not in scan.variables


def test_standalone_dat_without_summary_defaults_to_qz_and_allows_negative_batch_points(tmp_path):
    dat = tmp_path / "008001_psd_dd ().dat"
    dat.write_text("0.01 0.5 0.02\n0.02 -0.001 0.004\n0.03 0.0 0.002\n", encoding="utf-8")
    scan = load_pysared_scan([dat])
    assert scan.reduced_info is not None
    assert scan.reduced_info.angle_mode == "Qz"
    assert "default" in scan.reduced_info.angle_mode_source
    assert scan.reduced_info.mode == "Batch"
    assert list(scan.reduced_info.channels.keys()) == ["dd"]
    np.testing.assert_allclose(scan.reduced_info.channels["dd"].intensity, [0.5, -0.001, 0.0])


# ---------------------------------------------------------------------------
# 3. 4-channel polarization splitting, palette, and curvature forward compatibility
# ---------------------------------------------------------------------------
def test_4channel_flipper_splitting_palette_and_curvature():
    x = np.array([0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2])
    f1 = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
    f2 = np.array([1, 0, 0, 1, 1, 0, 0, 1], dtype=float)
    assert has_four_channel_flippers(f1, f2)
    assert not has_four_channel_flippers(f1, np.zeros_like(f1))

    groups = split_indices_by_flipper(x, f1, spin_mode="split", flipper2_data=f2)
    assert [g[0] for g in groups] == ["uu", "ud", "dd", "du"]
    for spin_key, _lbl, idx in groups:
        assert len(idx) == 2

    nsf = split_indices_by_flipper(x, f1, spin_mode="nsf", flipper2_data=f2)
    assert [g[0] for g in nsf] == ["uu", "dd"]
    sf = split_indices_by_flipper(x, f1, spin_mode="sf", flipper2_data=f2)
    assert [g[0] for g in sf] == ["ud", "du"]
    assert [g[0] for g in split_indices_by_flipper(x, f1, spin_mode="ud", flipper2_data=f2)] == ["ud"]
    assert [g[0] for g in split_indices_by_flipper(x, f1, spin_mode="du", flipper2_data=f2)] == ["du"]

    pal = spin_palette(0, 1)
    assert pal["uu"] == pal["up"]
    assert pal["dd"] == pal["down"]
    assert len({pal["uu"], pal["dd"], pal["ud"], pal["du"]}) == 4

    curves = split_by_flipper(x, np.ones_like(x), None, f1, spin_mode="split", flipper2_data=f2)
    assert [c.spin for c in curves] == ["uu", "ud", "dd", "du"]
    assert len({c.color for c in curves}) == 4

    # Curvature separates all 4 channels independently without mixing them
    counts_2d = np.zeros((8, 12), dtype=float)
    counts_2d[0::4, 5] = 100.0  # uu only
    warped = apply_curvature_by_spin(counts_2d, f1, None, 0.05, (2, 10), flipper2=f2)
    assert np.all(warped[1::4] == 0.0)  # ud untouched by uu signal
    assert np.all(warped[2::4] == 0.0)  # dd untouched
    assert np.all(warped[3::4] == 0.0)  # du untouched


def test_waterfall_order_sorts_reduced_and_nexus_scans_by_number():
    paths = [
        "custom.dat",
        "005594.nxs",
        "005560_uu () SFM.dat",
        "005572.nxs",
        "005550_SFM_Data_reduction_summary.txt",
    ]
    assert waterfall_order(paths) == [
        "005550_SFM_Data_reduction_summary.txt",
        "005560_uu () SFM.dat",
        "005572.nxs",
        "005594.nxs",
        "custom.dat",
    ]


# ---------------------------------------------------------------------------
# 4. Export format consistency & round-trip (2-ch and 4-ch)
# ---------------------------------------------------------------------------
def test_pysared_export_4ch_naming_summary_and_roundtrip(tmp_path):
    q = np.linspace(0.01, 0.1, 10)
    lam = 5.183
    th = np.degrees(np.arcsin(q * lam / (4.0 * np.pi)))
    curves = [
        PlottedCurve(
            label=f"{tag}",
            spin=tag,
            x=q,
            y=val * np.exp(-10.0 * q),
            y_err=0.01 * val * np.ones_like(q),
            color="#000000",
            indices=np.arange(len(q)),
            source_path=str(tmp_path / "009001.nxs"),
            wavelength=lam,
            x_units="Å⁻¹",
            resolution=np.full_like(q, 0.0002),
            theta_deg=th,
            native_qz=q,
        )
        for tag, val in (("du", 0.04), ("dd", 0.8), ("ud", 0.05), ("uu", 1.0))
    ]
    records: list[dict] = []
    written = write_pysared_dat(
        tmp_path / "009001.dat",
        curves,
        angle_mode="Qz",
        include_resolution=True,
        wavelength=lam,
        scan_records=records,
    )
    names = [p.name for p, _ in written]
    # Exported in canonical pySAred order: uu, ud, dd, du with exact SFM filename convention
    assert names == [
        "009001_uu () SFM.dat",
        "009001_ud () SFM.dat",
        "009001_dd () SFM.dat",
        "009001_du () SFM.dat",
    ]
    assert len(records) == 1
    rec = records[0]
    sum_path = write_pysared_summary(
        rec["directory"] / f"{rec['scan_stem']}_SFM_Data_reduction_summary.txt",
        input_file=rec["source_path"],
        output_files=rec["output_files"],
        components=rec["components"],
        angle_mode="Qz",
        wavelength=lam,
    )
    assert sum_path.name == "009001_SFM_Data_reduction_summary.txt"

    # Round-trip back through pysared_reader
    reloaded = load_pysared_scan([], summary_path=sum_path, opened_via_summary=True)
    assert reloaded.reduced_info is not None
    assert list(reloaded.reduced_info.channels.keys()) == ["uu", "ud", "dd", "du"]
    assert reloaded.reduced_info.wavelength == pytest.approx(lam)
    assert reloaded.reduced_info.angle_mode == "Qz"
    assert reloaded.reduced_info.summary is not None
    assert "4-state PNR" in reloaded.reduced_info.summary.unpack_mode
    np.testing.assert_allclose(reloaded.reduced_info.channels["uu"].qz, q, rtol=0, atol=1e-10)
    np.testing.assert_allclose(reloaded.reduced_info.channels["ud"].intensity, 0.05 * np.exp(-10.0 * q), rtol=1e-12)


# ---------------------------------------------------------------------------
# 5. End-to-end MainWindow & ScanPlotView UI integration
# ---------------------------------------------------------------------------
def test_mainwindow_loads_005560_reduced_data_all_tabs_and_guards_sources(qtbot, dialogs, tmp_path):
    hash_uu = _sha256(EXAMPLE_5560_UU)
    hash_dd = _sha256(EXAMPLE_5560_DD)
    hash_sum = _sha256(EXAMPLE_5560_SUMMARY)

    win = MainWindow()
    qtbot.addWidget(win)
    try:
        # Load via async FileLoadThread (as the File Open dialog and drag-and-drop do)
        win.start_load_files([EXAMPLE_5560_UU, EXAMPLE_5560_DD], clear_existing=True)
        qtbot.waitUntil(lambda: not win._load_jobs and len(win.loaded_scans) == 1, timeout=15000)

        assert len(win.loaded_scans) == 1
        assert len(win.loaded_readers) == 0  # No HDF5 handle opened
        scan = next(iter(win.loaded_scans.values()))
        assert scan.is_reduced is True
        assert scan.metadata.run_number == 5560
        assert "uu" in scan.reduced_info.channels and "dd" in scan.reduced_info.channels

        charts = win.view_charts
        assert charts.combo_x.currentData() == "Q"
        assert charts.combo_y.currentData() == "Reflectivity"
        assert len(charts._current_curves) == 2
        assert [c.label for c in charts._current_curves] == ["uu", "dd"]
        assert charts.curve_data_table.rowCount() == 276
        assert charts.curve_data_table.columnCount() == 10  # includes Resolution σ

        # Changing normalization does not double-normalize or drop pre-reduced data
        charts.combo_norm.setCurrentIndex(charts.combo_norm.findData("monitor"))
        assert len(charts._current_curves) == 2
        raw_uu = np.loadtxt(EXAMPLE_5560_UU)
        np.testing.assert_allclose(charts._current_curves[0].y, raw_uu[:, 1])

        # Spin filters work on reduced data
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("flipper1"))
        assert [c.label for c in charts._current_curves] == ["uu"]
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("flipper0"))
        assert [c.label for c in charts._current_curves] == ["dd"]
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("ud"))
        assert charts._current_curves == []
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("split"))
        assert len(charts._current_curves) == 2

        # Q <-> theta toggle works with summary wavelength (5.183 Å)
        charts._toggle_theta_q()
        assert charts.combo_x.currentData() == "th"
        expected_th = np.degrees(np.arcsin(raw_uu[:, 0] * 5.183 / (4.0 * np.pi)))
        np.testing.assert_allclose(charts._current_curves[0].x, expected_th, rtol=1e-12)
        charts._toggle_theta_q()
        assert charts.combo_x.currentData() == "Q"
        np.testing.assert_array_equal(charts._current_curves[0].x, raw_uu[:, 0])

        # Reduction tab disables raw-detector steps but keeps export enabled
        assert not charts.chk_overillumination.isEnabled()
        assert not charts.chk_subtract_bkg.isEnabled()
        assert charts.btn_export_dat.isEnabled()

        # File Hierarchy shows reduced channels and summary text cleanly
        assert win.view_hierarchy.tree.topLevelItemCount() == 1
        root_item = win.view_hierarchy.tree.topLevelItem(0)
        assert root_item.childCount() == 3  # uu, dd, summary.txt
        win.view_hierarchy._on_item_clicked(root_item.child(2), 0)
        assert "pySAred Data reduction Summary" in win.view_hierarchy.text_preview.toPlainText()

        # Metadata tab shows parsed pySAred summary info
        assert "5560" in win.view_metadata.lbl_exp_details.text()
        assert "5.183" in win.view_metadata.lbl_exp_details.text()
        assert win.view_metadata.table_motors.rowCount() >= 8

        # Detector & 2D Map tabs show reduced-data message cleanly
        assert "pre-reduced" in win.view_detector.lbl_frame_info.text().lower()
        assert "pre-reduced" in win.view_offspec.lbl_notice.text().lower()

        # Source-path safety guard refuses overwriting loaded .dat files!
        dialogs["errors"].clear()
        dialogs["path"] = EXAMPLE_DIR / "005560.dat"
        charts.export_pysared_dat()
        assert len(dialogs["errors"]) >= 1

        # Original files untouched byte-for-byte
        assert _sha256(EXAMPLE_5560_UU) == hash_uu
        assert _sha256(EXAMPLE_5560_DD) == hash_dd
        assert _sha256(EXAMPLE_5560_SUMMARY) == hash_sum
    finally:
        win.view_offspec.shutdown()


def test_mainwindow_incremental_add_merges_channels_and_overlays_with_nexus(qtbot, dialogs, tmp_path):
    win = MainWindow()
    qtbot.addWidget(win)
    try:
        # Load uu first, then add dd -> merges into one 2-channel scan
        assert win.load_file(EXAMPLE_5560_UU)
        assert len(win.loaded_scans) == 1
        assert len(win.view_charts._current_curves) == 1
        assert win.load_file(EXAMPLE_5560_DD)
        assert len(win.loaded_scans) == 1
        assert len(win.view_charts._current_curves) == 2

        # Add raw NeXus 005572.nxs -> overlays both scans cleanly (2 reduced + 2 raw = 4 curves)
        assert win.load_file(EXAMPLE_5572)
        assert len(win.loaded_scans) == 2
        charts = win.view_charts
        charts.combo_x.setCurrentIndex(charts.combo_x.findData("Q"))
        assert len(charts._current_curves) == 4
        labels = [c.label for c in charts._current_curves]
        assert any("#5560" in l and "uu" in l for l in labels)
        assert any("#5560" in l and "dd" in l for l in labels)
        assert any("#5572" in l and "u (OFF)" in l for l in labels)
        assert any("#5572" in l and "d (ON)" in l for l in labels)

        # Also works when switching Y to ROI_Counts (typical when .nxs was loaded first)
        charts.combo_y.setCurrentIndex(charts.combo_y.findData("ROI_Counts"))
        assert len(charts._current_curves) == 4

        # Export 005572.nxs alone as pySAred .dat + summary, then re-import into a fresh window!
        win.session_files_view.list_files.item(0).setCheckState(Qt.CheckState.Unchecked)  # uncheck 5560
        win.set_active_file(EXAMPLE_5572)
        charts.combo_norm.setCurrentIndex(charts.combo_norm.findData("monitor"))
        charts.chk_overillumination.setChecked(True)
        charts.spin_sample_length.setValue(20.0)
        charts.spin_skip_left.setValue(3)

        expected_by_tag = {
            canonical_pol_tag(c.spin, c.label): (c.x.copy(), c.y.copy(), c.y_err.copy())
            for c in charts._current_curves
        }
        assert set(expected_by_tag.keys()) == {"uu", "dd"}

        dialogs["path"] = tmp_path / "005572.dat"
        charts.combo_dat_angle.setCurrentIndex(charts.combo_dat_angle.findData("Qz"))
        written = charts.export_pysared_dat()
        assert written is not None and len(written) == 2
        assert (tmp_path / "005572_uu () SFM.dat").is_file()
        assert (tmp_path / "005572_dd () SFM.dat").is_file()
        exported_summary = tmp_path / "005572_SFM_Data_reduction_summary.txt"
        assert exported_summary.is_file()

        # Re-open the exported summary in a fresh MainWindow
        win2 = MainWindow()
        qtbot.addWidget(win2)
        try:
            assert win2.load_file(exported_summary)
            reloaded_curves = {c.spin: c for c in win2.view_charts._current_curves}
            assert set(reloaded_curves.keys()) == {"uu", "dd"}
            for tag in ("uu", "dd"):
                exp_q, exp_y, exp_err = expected_by_tag[tag]
                np.testing.assert_allclose(reloaded_curves[tag].x, exp_q, atol=1e-9)
                np.testing.assert_allclose(reloaded_curves[tag].y, exp_y, rtol=1e-12)
                np.testing.assert_allclose(reloaded_curves[tag].y_err, exp_err, rtol=1e-12)
        finally:
            win2.view_offspec.shutdown()
    finally:
        win.view_offspec.shutdown()


def test_mainwindow_4channel_reduced_display_styles_and_preferences(qtbot, tmp_path):
    dats, summary = _write_4ch_pysared_dataset(tmp_path, base="006200", unequal_lengths=True)
    settings = QSettings(str(tmp_path / "prefs4ch.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    try:
        assert win.load_file(summary)
        charts = win.view_charts
        assert len(charts._current_curves) == 4
        assert [c.spin for c in charts._current_curves] == ["uu", "ud", "dd", "du"]
        assert len({c.color for c in charts._current_curves}) == 4

        # Customize SF channel styles and verify preferences persistence
        charts.spin_style_controls["ud"]["colormap"].setCurrentText("Oranges")
        charts.spin_style_controls["ud"]["line_width"].setValue(3.5)
        charts.spin_style_controls["du"]["marker_size"].setValue(8.0)
        save_preferences(win)

        # SF-only filter
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("sf"))
        assert [c.spin for c in charts._current_curves] == ["ud", "du"]
        # NSF-only filter
        charts.combo_spin.setCurrentIndex(charts.combo_spin.findData("nsf"))
        assert [c.spin for c in charts._current_curves] == ["uu", "dd"]

        win2 = MainWindow(settings=settings)
        qtbot.addWidget(win2)
        try:
            assert win2.view_charts.spin_style_controls["ud"]["colormap"].currentText() == "Oranges"
            assert win2.view_charts.spin_style_controls["ud"]["line_width"].value() == pytest.approx(3.5)
            assert win2.view_charts.spin_style_controls["du"]["marker_size"].value() == pytest.approx(8.0)
        finally:
            win2.view_offspec.shutdown()
    finally:
        win.view_offspec.shutdown()
