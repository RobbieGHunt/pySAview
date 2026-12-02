"""Batch Export ('Export All…') dialog and guarded multi-format exporter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from PyQt6.QtCore import QSignalBlocker, Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.export_tables import (
    _safe_dat_stem,
    reflectivity_table,
    write_pysared_dat,
    write_pysared_summary,
    write_table,
)
from pySAview.core.metadata_comparison import build_metadata_comparison
from pySAview.core.models import ScanData
from pySAview.core.reduction.polarization import (
    canonical_pol_tag,
    detect_scan_polarization_mode,
    select_reduced_channels,
)
from pySAview.core.roi_record import ROIRecord, save_roi
from pySAview.core.source_safety import validate_output_path
from pySAview.core.waterfall import waterfall_order
from pySAview.ui import icons
from pySAview.ui.plot_tools import (
    record_export_directory,
    resolve_dialog_directory,
    save_plot_image,
)
from pySAview.ui.theme import set_semantic_role


@dataclass
class BatchExportConfig:
    """User-selected options for exporting one or more checked scans to a folder."""

    output_dir: Path
    selected_keys: list[str]
    subfolder_per_scan: bool = False
    export_pysared_dat: bool = True
    dat_angle_mode: str = "Qz"
    dat_include_resolution: bool = True
    export_reflectivity_tsv: bool = True
    tsv_mode: str = "per_scan"  # "per_scan" | "combined" | "both"
    export_chart_image: bool = True
    image_format: str = "png"  # "png" | "svg"
    chart_combined: bool = True
    chart_per_scan: bool = False
    export_offspec_image: bool = False
    export_offspec_tsv: bool = False
    export_metadata_tsv: bool = False
    export_roi_json: bool = False


@dataclass
class BatchExportResult:
    """Summary of written files and any per-item warnings/errors."""

    written_files: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False


def build_scan_stems(keys: Sequence[str], scans: Mapping[str, ScanData]) -> dict[str, str]:
    """Return unique, filesystem-safe filename stems for each scan key."""
    raw_stems: list[tuple[str, str]] = []
    for idx, key in enumerate(keys):
        scan = scans.get(key)
        if scan is not None and scan.is_reduced and scan.reduced_info is not None and scan.reduced_info.base_name:
            base = _safe_dat_stem(scan.reduced_info.base_name)
        elif scan is not None and scan.file_path:
            base = _safe_dat_stem(Path(scan.file_path).stem)
        elif scan is not None and scan.display_name:
            base = _safe_dat_stem(scan.display_name)
        else:
            base = f"scan_{idx + 1}"
        raw_stems.append((key, base))

    counts: dict[str, int] = {}
    for _k, stem in raw_stems:
        counts[stem.lower()] = counts.get(stem.lower(), 0) + 1

    seen: dict[str, int] = {}
    resolved: dict[str, str] = {}
    for key, stem in raw_stems:
        low = stem.lower()
        if counts[low] <= 1:
            resolved[key] = stem
        else:
            n = seen.get(low, 0) + 1
            seen[low] = n
            resolved[key] = f"{stem}_{n}"
    return resolved


def _scan_output_dir(config: BatchExportConfig, stem: str) -> Path:
    return config.output_dir / stem if config.subfolder_per_scan else config.output_dir


def _expected_pysared_filenames(
    scan: ScanData,
    stem: str,
    curves: Sequence[Any] | None = None,
    *,
    spin_mode: str = "split",
) -> list[str]:
    """Predict canonical pySAred .dat + summary filenames for a single scan."""
    names: list[str] = []
    pol_tags: list[str | None] = []
    if curves:
        for c in curves:
            pol_tags.append(canonical_pol_tag(getattr(c, "spin", None), getattr(c, "label", "")))
    elif scan.is_reduced and scan.reduced_info is not None:
        avail = list(scan.reduced_info.channels.keys())
        kept = select_reduced_channels(avail, spin_mode)
        if not kept:
            return []
        pol_tags = [canonical_pol_tag(ch) for ch in kept]
    else:
        mode = detect_scan_polarization_mode(scan)
        if mode == "nr" or spin_mode == "all":
            pol_tags = [None]
        elif mode == "4ch":
            all_4 = ["uu", "ud", "dd", "du"]
            allowed_map = {
                "split": all_4,
                "nsf": ["uu", "dd"],
                "sf": ["ud", "du"],
                "flipper1": ["uu"],
                "uu": ["uu"],
                "flipper0": ["dd"],
                "dd": ["dd"],
                "ud": ["ud"],
                "du": ["du"],
            }
            pol_tags = list(allowed_map.get(spin_mode, all_4))
        else:
            allowed_2 = {
                "split": ["uu", "dd"],
                "nsf": ["uu", "dd"],
                "flipper1": ["uu"],
                "uu": ["uu"],
                "flipper0": ["dd"],
                "dd": ["dd"],
                "sf": [],
                "ud": [],
                "du": [],
            }
            pol_tags = list(allowed_2.get(spin_mode, ["uu", "dd"]))
            if not pol_tags:
                return []

    used: set[str] = set()
    for idx, tag in enumerate(pol_tags):
        if tag is not None:
            cand = f"{stem}_{tag} () SFM.dat"
            if cand in used:
                cand = f"{stem}_{tag}_{idx + 1} () SFM.dat"
        elif len(pol_tags) == 1:
            cand = f"{stem} () SFM.dat"
        else:
            cand = f"{stem}_{idx + 1} () SFM.dat"
        used.add(cand)
        names.append(cand)
    names.append(f"{stem}_SFM_Data_reduction_summary.txt")
    return names


def _offspec_axis_suffix(view_offspec) -> str:
    if view_offspec is None:
        return ""
    axes = view_offspec.combo_axes.currentData()
    return {"point": "", "th": "_theta", "alpha": "_alpha", "q": "_q"}.get(axes, "")


def plan_batch_export_paths(
    config: BatchExportConfig,
    scans: Mapping[str, ScanData],
    *,
    curves_by_key: Mapping[str, Sequence[Any]] | None = None,
    offspec_axis_suffix: str = "",
    spin_mode: str = "split",
) -> list[Path]:
    """Compute every target file path that ``execute_batch_export`` will write."""
    selected = [k for k in config.selected_keys if k in scans]
    if not selected:
        return []
    stems = build_scan_stems(selected, scans)
    ext = "svg" if str(config.image_format).lower() == "svg" else "png"
    planned: list[Path] = []

    if config.export_chart_image and config.chart_combined:
        planned.append(config.output_dir / f"reflectivity_overlay.{ext}")
    if config.export_reflectivity_tsv and config.tsv_mode in ("combined", "both"):
        planned.append(config.output_dir / "reflectivity_combined.txt")
    if config.export_metadata_tsv:
        planned.append(config.output_dir / "metadata_comparison.txt")

    for key in selected:
        scan = scans[key]
        stem = stems[key]
        sdir = _scan_output_dir(config, stem)
        scan_curves = curves_by_key.get(key) if curves_by_key else None

        if config.export_pysared_dat:
            for fname in _expected_pysared_filenames(scan, stem, scan_curves, spin_mode=spin_mode):
                planned.append(sdir / fname)
        if config.export_reflectivity_tsv and config.tsv_mode in ("per_scan", "both"):
            planned.append(sdir / f"{stem}_reflectivity.txt")
        if config.export_chart_image and config.chart_per_scan:
            planned.append(sdir / f"{stem}_reflectivity.{ext}")
        if scan.has_detector_2d:
            if config.export_offspec_image:
                planned.append(sdir / f"{stem}_offspecular{offspec_axis_suffix}.{ext}")
            if config.export_offspec_tsv:
                planned.append(sdir / f"{stem}_offspecular{offspec_axis_suffix}.txt")
            if config.export_roi_json and (
                scan.working_roi_record or scan.working_detector_roi or scan.detector_roi
            ):
                planned.append(sdir / f"{stem}_roi.json")

    return planned


def _build_scan_roi_record(scan: ScanData) -> ROIRecord | None:
    if scan.working_roi_record is not None:
        return scan.working_roi_record
    if not scan.has_detector_2d or scan.detector_shape is None or not scan.file_path:
        return None
    shape = scan.detector_shape
    if len(shape) != 3:
        return None
    n_frames = int(shape[0])
    det_disp_shape = (int(shape[2]), int(shape[1]))  # displayed (ny, nx)
    roi = scan.working_detector_roi or scan.detector_roi
    if roi is None or len(roi) != 4:
        return None
    return ROIRecord(
        mode="fixed",
        detector_shape=det_disp_shape,
        frame_count=n_frames,
        bounds=(tuple(float(v) for v in roi),),
        source_path=str(scan.file_path),
    )


def _wait_offspec_ready(
    view_offspec,
    timeout_s: float = 30.0,
    is_cancelled: Callable[[], bool] | None = None,
) -> tuple[bool, str]:
    """Wait for active OffSpecularView background compute jobs; exits immediately on failure/cancel."""
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    deadline = time.monotonic() + timeout_s
    while view_offspec._jobs and time.monotonic() < deadline:
        if is_cancelled is not None and is_cancelled():
            return False, "Export cancelled while computing 2D off-specular map."
        if app is not None:
            app.processEvents()
        time.sleep(0.015)
    if app is not None:
        app.processEvents()
    if is_cancelled is not None and is_cancelled():
        return False, "Export cancelled while computing 2D off-specular map."
    if view_offspec._jobs:
        return False, "Timed out computing 2D off-specular map."
    if view_offspec.has_export_data():
        return True, ""
    status_lbl = getattr(view_offspec, "lbl_status", None)
    hint = status_lbl.text().strip() if status_lbl is not None else ""
    if hint:
        return False, f"2D off-specular map unavailable ({hint})."
    return False, "2D off-specular map could not be computed for this scan."


def _collect_all_source_paths(
    source_paths: Sequence[str],
    loaded_scans: Mapping[str, ScanData],
) -> list[str]:
    sources: list[str] = [str(p) for p in source_paths if p]
    for scan in loaded_scans.values():
        if hasattr(scan, "all_source_paths"):
            for sp in scan.all_source_paths():
                if sp and sp not in sources:
                    sources.append(str(sp))
        elif getattr(scan, "file_path", None) and scan.file_path not in sources:
            sources.append(str(scan.file_path))
    return sources


def execute_batch_export(
    config: BatchExportConfig,
    *,
    view_charts,
    loaded_scans: Mapping[str, ScanData],
    source_paths: Sequence[str],
    view_offspec=None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> BatchExportResult:
    """Execute a validated batch export without mutating source files or view state."""
    result = BatchExportResult()
    selected = [k for k in config.selected_keys if k in loaded_scans]
    if not selected:
        result.warnings.append("No scans selected for export.")
        return result

    sources = _collect_all_source_paths(source_paths, loaded_scans)
    stems = build_scan_stems(selected, loaded_scans)
    ext = "svg" if str(config.image_format).lower() == "svg" else "png"
    axis_suffix = _offspec_axis_suffix(view_offspec)
    spin_mode = str(view_charts.combo_spin.currentData() or "split")

    # Pre-validate all planned paths up front against source measurement files
    planned_paths = plan_batch_export_paths(
        config,
        loaded_scans,
        offspec_axis_suffix=axis_suffix,
        spin_mode=spin_mode,
    )
    for target in planned_paths:
        validate_output_path(target, sources)

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        result.errors.append(f"Could not create output folder '{config.output_dir}': {err}")
        return result

    # Snapshot ScanPlotView, OffSpecularView & MainWindow dirty-tracking state
    orig_overlay_keys = list(getattr(view_charts, "_overlay_keys", []))
    orig_has_explicit = bool(getattr(view_charts, "_has_explicit_overlay_keys", False))
    orig_waterfall = bool(view_charts.chk_waterfall.isChecked())
    orig_log_y = bool(view_charts.chk_log_y.isChecked())
    orig_offspec_scan = getattr(view_offspec, "scan_data", None) if view_offspec is not None else None
    orig_offspec_spin = (
        view_offspec.combo_spin.currentData()
        if (view_offspec is not None and hasattr(view_offspec, "combo_spin"))
        else None
    )
    win = view_charts.window() if hasattr(view_charts, "window") else None
    has_dirty_guard = win is not None and hasattr(win, "_suppress_dirty_tracking")
    orig_suppress_dirty = bool(getattr(win, "_suppress_dirty_tracking", False)) if has_dirty_guard else False
    if has_dirty_guard:
        win._suppress_dirty_tracking = True

    total_steps = max(1, len(selected) + 3)
    step = 0

    def report(label: str) -> None:
        nonlocal step
        step += 1
        if progress_cb is not None:
            progress_cb(min(step, total_steps), total_steps, label)
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def cancelled() -> bool:
        if is_cancelled is not None and is_cancelled():
            result.cancelled = True
            return True
        return False

    try:
        # 1. Combined-overlay pass (only needed when combined chart image or combined TSV is requested)
        need_combined_pass = bool(
            (config.export_chart_image and config.chart_combined)
            or (config.export_reflectivity_tsv and config.tsv_mode in ("combined", "both"))
        )
        if need_combined_pass and not cancelled():
            view_charts.set_overlay_keys(selected)
            combined_curves = list(view_charts._current_curves)
            axis_labels = getattr(view_charts, "_axis_labels", ("X", "Y"))
            processing_status = view_charts.processing_status
            processing_warnings = list(getattr(view_charts, "_processing_warnings", []))

            if config.export_chart_image and config.chart_combined and not cancelled():
                report("Exporting combined chart image…")
                if combined_curves:
                    try:
                        img_target = validate_output_path(config.output_dir / f"reflectivity_overlay.{ext}", sources)
                        save_plot_image(view_charts.plot_widget.plotItem, img_target)
                        result.written_files.append(img_target)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"Combined chart image: {err}")
                else:
                    result.warnings.append("Combined chart image skipped: no plottable curves.")

            if config.export_reflectivity_tsv and config.tsv_mode in ("combined", "both") and not cancelled():
                report("Exporting combined reflectivity TSV…")
                if combined_curves:
                    try:
                        tsv_target = validate_output_path(config.output_dir / "reflectivity_combined.txt", sources)
                        header, cols, rows = reflectivity_table(
                            combined_curves, *axis_labels, processing_status, processing_warnings
                        )
                        write_table(tsv_target, header, cols, rows, sources)
                        result.written_files.append(tsv_target)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"Combined reflectivity TSV: {err}")
                else:
                    result.warnings.append("Combined reflectivity TSV skipped: no plottable curves.")

        if config.export_metadata_tsv and not cancelled():
            report("Exporting metadata comparison TSV…")
            try:
                comp = build_metadata_comparison([loaded_scans[k] for k in selected])
                if comp.rows:
                    meta_target = validate_output_path(config.output_dir / "metadata_comparison.txt", sources)
                    header, cols, rows = comp.to_tsv_parts()
                    write_table(meta_target, header, cols, rows, sources)
                    result.written_files.append(meta_target)
            except Exception as err:  # noqa: BLE001
                result.errors.append(f"Metadata comparison TSV: {err}")

        # 2. Per-scan exports (pySAred .dat + summary, per-scan TSV, ROI JSON, per-scan chart image)
        lam = float(view_charts.spin_wavelength.value())
        norm_mode = str(view_charts.combo_norm.currentData() or "raw")
        need_per_scan_curves = bool(
            config.export_pysared_dat
            or (config.export_reflectivity_tsv and config.tsv_mode in ("per_scan", "both"))
            or (config.export_chart_image and config.chart_per_scan)
        )

        # Temporarily suppress waterfall offsets during per-scan evaluation without touching chk_log_y
        if need_per_scan_curves and orig_waterfall:
            with QSignalBlocker(view_charts.chk_waterfall):
                view_charts.chk_waterfall.setChecked(False)

        for key in selected:
            if cancelled():
                break
            scan = loaded_scans[key]
            stem = stems[key]
            sdir = _scan_output_dir(config, stem)
            try:
                sdir.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                result.errors.append(f"{stem}: could not create folder '{sdir}': {err}")
                continue
            report(f"Exporting {stem}…")

            scan_curves: list[Any] = []
            scan_axis_labels = getattr(view_charts, "_axis_labels", ("X", "Y"))
            scan_proc_status = ""
            scan_proc_warnings: list[str] = []
            if need_per_scan_curves:
                view_charts.set_overlay_keys([key])
                scan_curves = list(view_charts._current_curves)
                scan_axis_labels = getattr(view_charts, "_axis_labels", ("X", "Y"))
                scan_proc_status = view_charts.processing_status
                scan_proc_warnings = list(getattr(view_charts, "_processing_warnings", []))

            # Per-scan pySAred .dat + summary
            if config.export_pysared_dat and not cancelled():
                if scan_curves:
                    try:
                        prepared = view_charts.prepare_pysared_curves(
                            scan_curves,
                            angle_mode=config.dat_angle_mode,
                            include_resolution=config.dat_include_resolution,
                        )
                        dat_base = validate_output_path(sdir / f"{stem} () SFM.dat", sources)
                        scan_records: list[dict[str, Any]] = []
                        written_dats = write_pysared_dat(
                            dat_base,
                            prepared,
                            angle_mode=config.dat_angle_mode,
                            include_resolution=config.dat_include_resolution,
                            remove_zeros=False,
                            wavelength=lam,
                            source_paths=sources,
                            scan_records=scan_records,
                        )
                        for p, _cnt in written_dats:
                            result.written_files.append(p)
                        for rec in scan_records:
                            rec_lam = (
                                float(scan.reduced_info.wavelength)
                                if (scan.is_reduced and scan.reduced_info and scan.reduced_info.wavelength)
                                else lam
                            )
                            sum_target = rec["directory"] / f"{rec['scan_stem']}_SFM_Data_reduction_summary.txt"
                            sum_path = write_pysared_summary(
                                sum_target,
                                input_file=rec["source_path"] or str(dat_base),
                                output_files=rec["output_files"],
                                components=rec["components"],
                                angle_mode=config.dat_angle_mode,
                                wavelength=rec_lam,
                                scan=scan,
                                norm_mode=norm_mode,
                                source_paths=sources,
                            )
                            result.written_files.append(sum_path)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"{stem} (pySAred .dat): {err}")
                else:
                    result.warnings.append(f"{stem}: skipped pySAred .dat (no plottable curves).")

            # Per-scan Reflectivity TSV
            if config.export_reflectivity_tsv and config.tsv_mode in ("per_scan", "both") and not cancelled():
                if scan_curves:
                    try:
                        tsv_target = validate_output_path(sdir / f"{stem}_reflectivity.txt", sources)
                        header, cols, rows = reflectivity_table(
                            scan_curves, *scan_axis_labels, scan_proc_status, scan_proc_warnings
                        )
                        write_table(tsv_target, header, cols, rows, sources)
                        result.written_files.append(tsv_target)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"{stem} (reflectivity TSV): {err}")
                else:
                    result.warnings.append(f"{stem}: skipped reflectivity TSV (no plottable curves).")

            # Per-scan Chart Image (already plotted for [key] above)
            if config.export_chart_image and config.chart_per_scan and not cancelled():
                if scan_curves:
                    try:
                        img_target = validate_output_path(sdir / f"{stem}_reflectivity.{ext}", sources)
                        save_plot_image(view_charts.plot_widget.plotItem, img_target)
                        result.written_files.append(img_target)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"{stem} (chart image): {err}")
                else:
                    result.warnings.append(f"{stem}: skipped chart image (no plottable curves).")

            # Signal ROI JSON
            if config.export_roi_json and scan.has_detector_2d and not cancelled():
                try:
                    rec = _build_scan_roi_record(scan)
                    if rec is not None:
                        roi_target = validate_output_path(sdir / f"{stem}_roi.json", sources)
                        save_roi(roi_target, rec, source_paths=sources, overwrite=True)
                        result.written_files.append(roi_target)
                    else:
                        result.warnings.append(f"{stem}: no ROI available to export.")
                except Exception as err:  # noqa: BLE001
                    result.errors.append(f"{stem} (ROI JSON): {err}")

            # 2D Off-Specular Map (image and/or TSV)
            if (config.export_offspec_image or config.export_offspec_tsv) and view_offspec is not None and not cancelled():
                if not scan.has_detector_2d:
                    result.warnings.append(f"{stem}: skipped 2D Map (no 2D detector data).")
                else:
                    try:
                        need_reload = view_offspec.scan_data is not scan or not view_offspec.has_export_data()
                        if need_reload:
                            view_offspec.set_data(scan)
                        # Restore user's intended spin mode across mixed NR/PNR batches
                        if orig_offspec_spin is not None and hasattr(view_offspec, "combo_spin"):
                            spin_idx = view_offspec.combo_spin.findData(orig_offspec_spin)
                            if spin_idx >= 0 and view_offspec.combo_spin.currentIndex() != spin_idx:
                                with QSignalBlocker(view_offspec.combo_spin):
                                    view_offspec.combo_spin.setCurrentIndex(spin_idx)
                                need_reload = True
                        if need_reload or not view_offspec.has_export_data():
                            view_offspec._request_compute()
                            ready, fail_reason = _wait_offspec_ready(
                                view_offspec, is_cancelled=cancelled
                            )
                            if not ready:
                                if result.cancelled:
                                    break
                                raise RuntimeError(fail_reason)
                        if config.export_offspec_image and not cancelled():
                            map_img = validate_output_path(
                                sdir / f"{stem}_offspecular{axis_suffix}.{ext}", sources
                            )
                            save_plot_image(view_offspec.plot.getPlotItem(), map_img)
                            result.written_files.append(map_img)
                        if config.export_offspec_tsv and not cancelled():
                            map_tsv = validate_output_path(
                                sdir / f"{stem}_offspecular{axis_suffix}.txt", sources
                            )
                            write_table(map_tsv, *view_offspec.export_table(), sources)
                            result.written_files.append(map_tsv)
                    except Exception as err:  # noqa: BLE001
                        result.errors.append(f"{stem} (2D Map): {err}")
    finally:
        # Restore exact original ScanPlotView, OffSpecularView & dirty-tracking state
        with QSignalBlocker(view_charts.chk_waterfall):
            view_charts.chk_waterfall.setChecked(orig_waterfall)
        with QSignalBlocker(view_charts.chk_log_y):
            view_charts.chk_log_y.setChecked(orig_log_y)
        view_charts.combo_waterfall_mode.setEnabled(orig_waterfall)
        view_charts.spin_waterfall_spacing.setEnabled(orig_waterfall)
        if orig_has_explicit:
            view_charts.set_overlay_keys(orig_overlay_keys)
        else:
            view_charts._has_explicit_overlay_keys = False
            view_charts._overlay_keys = orig_overlay_keys
            view_charts._update_plot()
        if view_offspec is not None and (config.export_offspec_image or config.export_offspec_tsv):
            if view_offspec.scan_data is not orig_offspec_scan:
                view_offspec.set_data(orig_offspec_scan)
            if orig_offspec_spin is not None and hasattr(view_offspec, "combo_spin"):
                spin_idx = view_offspec.combo_spin.findData(orig_offspec_spin)
                if spin_idx >= 0 and view_offspec.combo_spin.currentIndex() != spin_idx:
                    view_offspec.combo_spin.setCurrentIndex(spin_idx)
        if has_dirty_guard:
            win._suppress_dirty_tracking = orig_suppress_dirty

    return result


class BatchExportDialog(QDialog):
    """Modal dialog for batch-exporting checked scans across multiple formats into one folder."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        loaded_scans: Mapping[str, ScanData],
        checked_keys: Sequence[str],
        view_charts,
        view_offspec=None,
        source_paths: Sequence[str] = (),
        is_dark: bool = False,
    ) -> None:
        super().__init__(parent)
        self._loaded_scans = dict(loaded_scans)
        self._checked_keys = list(checked_keys)
        self._view_charts = view_charts
        self._view_offspec = view_offspec
        self._source_paths = _collect_all_source_paths(source_paths, self._loaded_scans)
        self._is_dark = bool(is_dark)
        self._cancel_requested = False
        self._exporting = False
        self.last_result: BatchExportResult | None = None

        self.setWindowTitle("Batch Export Checked Scans (Export All)")
        self.resize(620, 620)
        self.setMinimumSize(460, 440)
        self._init_ui()
        self._update_preview()

    def _init_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(10)

        # 1. Output Folder
        grp_dir = QGroupBox("Output Folder")
        dir_layout = QVBoxLayout(grp_dir)
        dir_row = QHBoxLayout()
        self.edit_dir = QLineEdit()
        self.edit_dir.setAccessibleName("Batch export output folder")
        self.edit_dir.setPlaceholderText("Choose destination folder…")
        default_dir = resolve_dialog_directory(self.parent(), prefer_export=True)
        if default_dir is not None:
            self.edit_dir.setText(str(default_dir))
        self.edit_dir.textChanged.connect(self._update_preview)
        dir_row.addWidget(self.edit_dir, 1)

        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setIcon(icons.get_icon("folder_open", is_dark=self._is_dark, size=16))
        self.btn_browse.setAccessibleName("Browse for output folder")
        self.btn_browse.clicked.connect(self._on_browse)
        dir_row.addWidget(self.btn_browse)
        dir_layout.addLayout(dir_row)

        self.chk_subfolder = QCheckBox("Create a subfolder per scan")
        self.chk_subfolder.setAccessibleName("Create a subfolder per scan")
        self.chk_subfolder.setToolTip("Place each scan's individual files inside <output_folder>/<scan_stem>/.")
        self.chk_subfolder.toggled.connect(self._update_preview)
        dir_layout.addWidget(self.chk_subfolder)
        layout.addWidget(grp_dir)

        # 2. Scans Selection
        grp_scans = QGroupBox("Scans to Export")
        scans_layout = QVBoxLayout(grp_scans)
        hdr_row = QHBoxLayout()
        self.lbl_scans_count = QLabel("")
        hdr_row.addWidget(self.lbl_scans_count, 1)
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(lambda: self._set_all_scans_checked(True))
        btn_none = QPushButton("Select None")
        btn_none.clicked.connect(lambda: self._set_all_scans_checked(False))
        hdr_row.addWidget(btn_all)
        hdr_row.addWidget(btn_none)
        scans_layout.addLayout(hdr_row)

        self.list_scans = QListWidget()
        self.list_scans.setAccessibleName("Scans included in batch export")
        self.list_scans.setMaximumHeight(130)
        ordered_keys = waterfall_order(list(self._loaded_scans.keys()))
        checked_set = set(self._checked_keys)
        default_all = not checked_set
        for key in ordered_keys:
            scan = self._loaded_scans[key]
            pol = {"4ch": "4-ch PNR", "2ch": "2-ch PNR", "nr": "NR"}[detect_scan_polarization_mode(scan)]
            rn = f"#{scan.metadata.run_number} — " if scan.metadata.run_number is not None else ""
            name = scan.display_name or Path(scan.file_path).name
            item = QListWidgetItem(f"{rn}{name} ({pol})")
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            is_sel = True if default_all else (key in checked_set)
            item.setCheckState(Qt.CheckState.Checked if is_sel else Qt.CheckState.Unchecked)
            self.list_scans.addItem(item)
        self.list_scans.itemChanged.connect(self._update_preview)
        scans_layout.addWidget(self.list_scans)
        layout.addWidget(grp_scans)

        # 3. Export Formats
        grp_fmt = QGroupBox("Formats to Export")
        fmt_layout = QVBoxLayout(grp_fmt)
        fmt_layout.setSpacing(8)

        # pySAred .dat
        self.chk_pysared = QCheckBox("pySAred Reflectivity (.dat + companion reduction summary .txt)")
        self.chk_pysared.setChecked(True)
        self.chk_pysared.toggled.connect(self._update_preview)
        fmt_layout.addWidget(self.chk_pysared)

        pysared_sub = QHBoxLayout()
        pysared_sub.setContentsMargins(22, 0, 0, 0)
        lbl_unit = QLabel("Angle units:")
        self.combo_dat_angle = QComboBox()
        self.combo_dat_angle.addItem("Qz (Å⁻¹)", "Qz")
        self.combo_dat_angle.addItem("Degrees (θ)", "Degrees")
        self.combo_dat_angle.addItem("Radians (θ)", "Radians")
        cur_angle = self._view_charts.combo_dat_angle.currentData() or "Qz"
        idx_ang = self.combo_dat_angle.findData(cur_angle)
        if idx_ang >= 0:
            self.combo_dat_angle.setCurrentIndex(idx_ang)
        lbl_unit.setBuddy(self.combo_dat_angle)
        self.chk_dat_res = QCheckBox("Include resolution column")
        self.chk_dat_res.setChecked(bool(self._view_charts.chk_include_resolution.isChecked()))
        pysared_sub.addWidget(lbl_unit)
        pysared_sub.addWidget(self.combo_dat_angle)
        pysared_sub.addSpacing(12)
        pysared_sub.addWidget(self.chk_dat_res)
        pysared_sub.addStretch(1)
        fmt_layout.addLayout(pysared_sub)

        # Reflectivity TSV
        self.chk_tsv = QCheckBox("Reflectivity Data Table (tab-delimited .txt, unshifted linear values)")
        self.chk_tsv.setChecked(True)
        self.chk_tsv.toggled.connect(self._update_preview)
        fmt_layout.addWidget(self.chk_tsv)

        tsv_sub = QHBoxLayout()
        tsv_sub.setContentsMargins(22, 0, 0, 0)
        lbl_tsv_mode = QLabel("Layout:")
        self.combo_tsv_mode = QComboBox()
        self.combo_tsv_mode.addItem("One file per scan", "per_scan")
        self.combo_tsv_mode.addItem("Single combined table", "combined")
        self.combo_tsv_mode.addItem("Both per-scan and combined", "both")
        self.combo_tsv_mode.currentIndexChanged.connect(self._update_preview)
        lbl_tsv_mode.setBuddy(self.combo_tsv_mode)
        tsv_sub.addWidget(lbl_tsv_mode)
        tsv_sub.addWidget(self.combo_tsv_mode)
        tsv_sub.addStretch(1)
        fmt_layout.addLayout(tsv_sub)

        # Scan Chart Image
        self.chk_chart_img = QCheckBox("Scan Chart Figure")
        self.chk_chart_img.setChecked(True)
        self.chk_chart_img.toggled.connect(self._update_preview)
        fmt_layout.addWidget(self.chk_chart_img)

        img_sub = QHBoxLayout()
        img_sub.setContentsMargins(22, 0, 0, 0)
        lbl_img_fmt = QLabel("Format:")
        self.combo_img_fmt = QComboBox()
        self.combo_img_fmt.addItem("PNG", "png")
        self.combo_img_fmt.addItem("SVG (vector)", "svg")
        self.combo_img_fmt.currentIndexChanged.connect(self._update_preview)
        lbl_img_fmt.setBuddy(self.combo_img_fmt)
        self.chk_chart_combined = QCheckBox("Combined / waterfall chart")
        self.chk_chart_combined.setChecked(True)
        self.chk_chart_combined.toggled.connect(self._update_preview)
        self.chk_chart_per_scan = QCheckBox("Individual plot per scan")
        self.chk_chart_per_scan.setChecked(False)
        self.chk_chart_per_scan.toggled.connect(self._update_preview)
        img_sub.addWidget(lbl_img_fmt)
        img_sub.addWidget(self.combo_img_fmt)
        img_sub.addSpacing(8)
        img_sub.addWidget(self.chk_chart_combined)
        img_sub.addWidget(self.chk_chart_per_scan)
        img_sub.addStretch(1)
        fmt_layout.addLayout(img_sub)

        # 2D Off-Specular Map (raw .nxs)
        offspec_row = QHBoxLayout()
        self.chk_offspec_img = QCheckBox("2D Off-Specular Map Image (raw .nxs)")
        self.chk_offspec_img.setChecked(False)
        self.chk_offspec_img.setEnabled(self._view_offspec is not None)
        self.chk_offspec_img.toggled.connect(self._update_preview)
        self.chk_offspec_tsv = QCheckBox("2D Map Data (TSV)")
        self.chk_offspec_tsv.setChecked(False)
        self.chk_offspec_tsv.setEnabled(self._view_offspec is not None)
        self.chk_offspec_tsv.toggled.connect(self._update_preview)
        offspec_row.addWidget(self.chk_offspec_img)
        offspec_row.addWidget(self.chk_offspec_tsv)
        offspec_row.addStretch(1)
        fmt_layout.addLayout(offspec_row)

        # Metadata comparison + ROI JSON
        extra_row = QHBoxLayout()
        self.chk_meta_tsv = QCheckBox("Metadata comparison table (TSV)")
        self.chk_meta_tsv.setChecked(False)
        self.chk_meta_tsv.toggled.connect(self._update_preview)
        self.chk_roi_json = QCheckBox("Signal ROI definition (.roi.json)")
        self.chk_roi_json.setChecked(False)
        self.chk_roi_json.toggled.connect(self._update_preview)
        extra_row.addWidget(self.chk_meta_tsv)
        extra_row.addWidget(self.chk_roi_json)
        extra_row.addStretch(1)
        fmt_layout.addLayout(extra_row)

        layout.addWidget(grp_fmt)
        layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # Preview & Progress
        self.lbl_preview = QLabel("")
        self.lbl_preview.setWordWrap(True)
        set_semantic_role(self.lbl_preview, "info", is_dark=self._is_dark)
        outer.addWidget(self.lbl_preview)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        outer.addWidget(self.progress)

        # Action Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_export = QPushButton("Export All")
        self.btn_export.setDefault(True)
        self.btn_export.setIcon(icons.get_icon("download", is_dark=self._is_dark, size=16))
        self.btn_export.clicked.connect(self._on_export)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_export)
        outer.addLayout(btn_row)

    def _on_browse(self) -> None:
        resolved = resolve_dialog_directory(self.parent(), prefer_export=True)
        start = self.edit_dir.text().strip() or (str(resolved) if resolved is not None else "")
        chosen = QFileDialog.getExistingDirectory(self, "Choose Batch Export Folder", start)
        if chosen:
            self.edit_dir.setText(chosen)

    def _set_all_scans_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.list_scans.blockSignals(True)
        for i in range(self.list_scans.count()):
            self.list_scans.item(i).setCheckState(state)
        self.list_scans.blockSignals(False)
        self._update_preview()

    def selected_scan_keys(self) -> list[str]:
        keys: list[str] = []
        for i in range(self.list_scans.count()):
            it = self.list_scans.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                k = it.data(Qt.ItemDataRole.UserRole)
                if k in self._loaded_scans:
                    keys.append(k)
        return keys

    def build_config(self) -> BatchExportConfig:
        out_text = self.edit_dir.text().strip()
        return BatchExportConfig(
            output_dir=Path(out_text) if out_text else Path("."),
            selected_keys=self.selected_scan_keys(),
            subfolder_per_scan=self.chk_subfolder.isChecked(),
            export_pysared_dat=self.chk_pysared.isChecked(),
            dat_angle_mode=str(self.combo_dat_angle.currentData() or "Qz"),
            dat_include_resolution=self.chk_dat_res.isChecked(),
            export_reflectivity_tsv=self.chk_tsv.isChecked(),
            tsv_mode=str(self.combo_tsv_mode.currentData() or "per_scan"),
            export_chart_image=self.chk_chart_img.isChecked(),
            image_format=str(self.combo_img_fmt.currentData() or "png"),
            chart_combined=self.chk_chart_combined.isChecked(),
            chart_per_scan=self.chk_chart_per_scan.isChecked(),
            export_offspec_image=self.chk_offspec_img.isChecked(),
            export_offspec_tsv=self.chk_offspec_tsv.isChecked(),
            export_metadata_tsv=self.chk_meta_tsv.isChecked(),
            export_roi_json=self.chk_roi_json.isChecked(),
        )

    def _update_preview(self) -> None:
        # Sync dependent sub-controls
        self.combo_dat_angle.setEnabled(self.chk_pysared.isChecked())
        self.chk_dat_res.setEnabled(self.chk_pysared.isChecked())
        self.combo_tsv_mode.setEnabled(self.chk_tsv.isChecked())
        img_on = self.chk_chart_img.isChecked()
        self.combo_img_fmt.setEnabled(img_on)
        self.chk_chart_combined.setEnabled(img_on)
        self.chk_chart_per_scan.setEnabled(img_on)

        selected = self.selected_scan_keys()
        self.lbl_scans_count.setText(f"{len(selected)} of {self.list_scans.count()} scans selected")
        cfg = self.build_config()
        spin_mode = str(self._view_charts.combo_spin.currentData() or "split")
        planned = plan_batch_export_paths(
            cfg,
            self._loaded_scans,
            offspec_axis_suffix=_offspec_axis_suffix(self._view_offspec),
            spin_mode=spin_mode,
        )
        has_dir = bool(self.edit_dir.text().strip())
        can_export = bool(selected) and bool(planned) and has_dir
        self.btn_export.setEnabled(can_export)
        if not selected:
            self.lbl_preview.setText("Select at least one scan to export.")
        elif not planned:
            self.lbl_preview.setText("Select at least one output format.")
        elif not has_dir:
            self.lbl_preview.setText(f"Ready to export ~{len(planned)} file(s). Choose an output folder.")
        else:
            self.lbl_preview.setText(
                f"Preview: ~{len(planned)} file(s) will be written to {cfg.output_dir} "
                "(source measurement files are protected)."
            )

    def _on_cancel(self) -> None:
        self._cancel_requested = True
        if self._exporting:
            self.btn_cancel.setEnabled(False)
            self.lbl_preview.setText("Cancelling export…")
            return
        super().reject()

    def reject(self) -> None:
        if self._exporting:
            self._on_cancel()
            return
        super().reject()

    def _on_export(self) -> None:
        cfg = self.build_config()
        if not self.edit_dir.text().strip():
            QMessageBox.warning(self, "Output Folder Required", "Please choose a destination folder.")
            return
        if not cfg.selected_keys:
            QMessageBox.warning(self, "No Scans Selected", "Select at least one scan to export.")
            return

        spin_mode = str(self._view_charts.combo_spin.currentData() or "split")
        planned = plan_batch_export_paths(
            cfg,
            self._loaded_scans,
            offspec_axis_suffix=_offspec_axis_suffix(self._view_offspec),
            spin_mode=spin_mode,
        )
        # Guard against overwriting any loaded source measurement file before asking to overwrite anything
        try:
            for p in planned:
                validate_output_path(p, self._source_paths)
        except Exception as err:  # noqa: BLE001
            QMessageBox.critical(self, "Protected Source File", str(err))
            return

        existing = [p for p in planned if p.exists()]
        if existing:
            preview_names = "\n".join(f"• {p.name}" for p in existing[:8])
            if len(existing) > 8:
                preview_names += f"\n… and {len(existing) - 8} more"
            reply = QMessageBox.question(
                self,
                "Overwrite Existing Export Files?",
                f"{len(existing)} existing file(s) in {cfg.output_dir} will be overwritten:\n\n"
                f"{preview_names}\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._cancel_requested = False
        self._exporting = True
        self.progress.setVisible(True)
        self.progress.setRange(0, max(1, len(cfg.selected_keys) + 3))
        self.progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.btn_cancel.setEnabled(True)

        def on_progress(val: int, total: int, label: str) -> None:
            self.progress.setMaximum(max(1, total))
            self.progress.setValue(val)
            self.lbl_preview.setText(label)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = execute_batch_export(
                cfg,
                view_charts=self._view_charts,
                loaded_scans=self._loaded_scans,
                source_paths=self._source_paths,
                view_offspec=self._view_offspec,
                progress_cb=on_progress,
                is_cancelled=lambda: self._cancel_requested,
            )
        except Exception as err:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self._exporting = False
            self.btn_export.setEnabled(True)
            self.btn_cancel.setEnabled(True)
            QMessageBox.critical(self, "Batch Export Failed", f"Batch export failed:\n{err}")
            return
        finally:
            if self._exporting:
                QApplication.restoreOverrideCursor()
                self._exporting = False
                self.btn_export.setEnabled(True)
                self.btn_cancel.setEnabled(True)

        self.last_result = res
        if res.written_files:
            record_export_directory(self.parent(), cfg.output_dir)

        msg = QMessageBox(self)
        if res.cancelled:
            msg.setWindowTitle("Batch Export Cancelled")
            msg.setIcon(QMessageBox.Icon.Information)
            summary = f"Export cancelled after writing {len(res.written_files)} file(s) to:\n{cfg.output_dir}"
        else:
            msg.setWindowTitle("Batch Export Complete" if not res.errors else "Batch Export Completed with Errors")
            msg.setIcon(QMessageBox.Icon.Warning if res.errors else QMessageBox.Icon.Information)
            summary = f"Wrote {len(res.written_files)} file(s) to:\n{cfg.output_dir}"
        if res.warnings:
            summary += f"\n\n{len(res.warnings)} warning(s)."
        if res.errors:
            summary += f"\n{len(res.errors)} error(s)."
        msg.setText(summary)
        details_parts: list[str] = []
        if res.written_files:
            details_parts.append("Written files:\n" + "\n".join(str(p) for p in res.written_files))
        if res.warnings:
            details_parts.append("Warnings:\n" + "\n".join(res.warnings))
        if res.errors:
            details_parts.append("Errors:\n" + "\n".join(res.errors))
        if details_parts:
            msg.setDetailedText("\n\n".join(details_parts))
        open_btn = msg.addButton("Open Output Folder", QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QMessageBox.StandardButton.Ok)
        msg.exec()
        if msg.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(cfg.output_dir.resolve())))

        if res.cancelled:
            super().reject()
        else:
            self.accept()
