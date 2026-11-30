import hashlib
import pytest
from pySAview.core.source_safety import validate_output_path
from pySAview.tests.test_processing_ui import scan
from pySAview.ui.scan_plot_view import ScanPlotView
from pySAview.ui.scan_plot_view import QFileDialog, QMessageBox
import numpy as np


def test_export_cannot_overwrite_measurement(qtbot, tmp_path, monkeypatch):
    source = tmp_path / "scan.nxs"
    source.write_bytes(b"original measurement")
    digest = hashlib.sha256(source.read_bytes()).digest()
    view = ScanPlotView()
    qtbot.addWidget(view)
    view.add_scan(scan(str(source)))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(source), "CSV"))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    view.export_data()
    assert hashlib.sha256(source.read_bytes()).digest() == digest


def test_output_guard_blocks_sources_and_hardlinks(tmp_path):
    source = tmp_path / "measurement.dat"
    source.write_bytes(b"counts")
    alias = tmp_path / "export.csv"
    alias.hardlink_to(source)
    for target in (source, alias, tmp_path / "other.NXS", tmp_path / "session.pysaview.h5"):
        with pytest.raises(ValueError):
            validate_output_path(target, [source])
    assert validate_output_path(tmp_path / "safe.csv", [source]).name == "safe.csv"


def test_output_guard_allow_session_permits_only_compound_extension(tmp_path):
    raw_nxs = tmp_path / "005572.nxs"
    raw_nxs.write_bytes(b"nexus")
    raw_dat = tmp_path / "005560_uu.dat"
    raw_dat.write_bytes(b"dat")
    hardlink_session = tmp_path / "alias.pysaview.h5"
    hardlink_session.hardlink_to(raw_nxs)

    # Default allow_session=False rejects .pysaview.h5
    with pytest.raises(ValueError):
        validate_output_path(tmp_path / "work.pysaview.h5", [raw_nxs, raw_dat])

    # allow_session=True accepts .pysaview.h5 (case-insensitive) when distinct from sources
    ok = validate_output_path(tmp_path / "work.pysaview.h5", [raw_nxs, raw_dat], allow_session=True)
    assert ok.name == "work.pysaview.h5"
    ok_upper = validate_output_path(tmp_path / "WORK.PYSAVIEW.H5", [raw_nxs, raw_dat], allow_session=True)
    assert ok_upper.name == "WORK.PYSAVIEW.H5"

    # allow_session=True still blocks plain .h5, .nxs, .nexus, .hdf5, .hdf, bare extension,
    # and any collision (direct or hardlink) with source_paths.
    for blocked in (
        tmp_path / "plain.h5",
        tmp_path / "other.nxs",
        tmp_path / "other.nexus",
        tmp_path / "other.hdf5",
        tmp_path / "other.hdf",
        tmp_path / ".pysaview.h5",
        raw_nxs,
        raw_dat,
        hardlink_session,
    ):
        with pytest.raises(ValueError):
            validate_output_path(blocked, [raw_nxs, raw_dat], allow_session=True)

    # Direct collision with a .pysaview.h5 explicitly in source_paths is also rejected.
    existing_session = tmp_path / "existing.pysaview.h5"
    existing_session.write_bytes(b"session")
    with pytest.raises(ValueError):
        validate_output_path(existing_session, [existing_session], allow_session=True)


def test_working_roi_is_independent_for_each_scan(qtbot):
    view = ScanPlotView()
    qtbot.addWidget(view)
    first, second = scan("first.nxs"), scan("second.nxs")
    original = (1., 3., 2., 4.)
    first.detector_roi = original
    second.detector_roi = (4., 6., 5., 7.)
    view.add_scan(first)
    view.add_scan(second)
    bounds = (10., 12., 20., 22.)
    view.update_roi_counts(np.array([1., 2., 3.]), bounds, file_path=first.file_path)
    assert first.detector_roi == original
    assert first.working_detector_roi == bounds
    assert second.working_detector_roi is None
    assert "ROI_Counts" not in second.variables
