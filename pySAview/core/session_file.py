"""Self-contained compressed HDF5 session format (``.pysaview.h5``) for pySAview.

A ``.pysaview.h5`` file embeds:
- Every raw NeXus scan's full HDF5 tree under ``/scans/scan_XXX/nexus/`` via
  ``h5py.Group.copy()``, preserving the original gzip-compressed detector chunks
  losslessly with zero re-compression.
- Every pre-reduced pySAred scan's channel arrays, companion summary text, and
  structured metadata under ``/scans/scan_XXX/reduced/``.
- Per-scan working ROI (fixed or tracked ``ROIRecord``), background ROI and
  ``ReductionParams``, ``AngleCalibration`` (including ``TransmittedBeamFit``),
  checked/active scan selection, and UI ``view_state``.

Original measurement files (``.nxs``, ``.dat``, ``.txt``) are strictly read-only
and are never modified or overwritten. Sessions reload with zero external files:
raw scans open lazily and read-only via ``NexusReader(session_path, root_group=...)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np

from pySAview.core.angle_calibration import AngleCalibration, TransmittedBeamFit
from pySAview.core.models import (
    PySAredSummary,
    ReducedChannelData,
    ReducedScanInfo,
    ScanData,
    ScanVariable,
)
from pySAview.core.nexus_reader import NexusReader, decode_attr_str, decode_val
from pySAview.core.pysared_reader import (
    DEFAULT_REDUCED_WAVELENGTH,
    _build_scan_from_reduced_info,
    _convert_angles,
)
from pySAview.core.reduction.pysared import ReductionParams
from pySAview.core.roi_record import CONVENTION as ROI_CONVENTION, ROIRecord
from pySAview.core.source_safety import (
    SESSION_EXTENSION,
    is_session_extension,
    validate_output_path,
)

SESSION_FORMAT = "pySAview-session"
SESSION_VERSION = 1

_UTF8_DTYPE = h5py.string_dtype(encoding="utf-8")

__all__ = [
    "SESSION_EXTENSION",
    "SESSION_FORMAT",
    "SESSION_VERSION",
    "SessionPayload",
    "is_session_path",
    "load_session",
    "save_session",
]


@dataclass
class SessionPayload:
    """Reconstructed session state returned by :func:`load_session`."""

    scans: list[ScanData]
    readers: dict[str, NexusReader]
    checked_keys: list[str]
    active_key: str | None
    view_state: dict[str, Any] = field(default_factory=dict)
    original_import_folder: str = ""
    session_path: str = ""

    def close_readers(self) -> None:
        """Close all open read-only ``NexusReader`` handles owned by this payload."""
        for reader in self.readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self.readers.clear()


def _open_h5_readonly(path: Path | str) -> h5py.File:
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:
        return h5py.File(path, "r")


def _has_session_version_attr(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with _open_h5_readonly(path) as handle:
            return "pysaview_session_version" in handle.attrs
    except Exception:
        return False


def is_session_path(path: Path | str) -> bool:
    """Return True if ``path`` is a ``.pysaview.h5`` path or an ``.h5`` session file.

    Checks the compound ``.pysaview.h5`` extension first, and for existing plain
    ``.h5`` files inspects the HDF5 root attribute ``pysaview_session_version``
    read-only.
    """
    p = Path(path)
    if is_session_extension(p):
        return True
    if p.suffix.lower() == ".h5" and p.is_file():
        return _has_session_version_attr(p)
    return False


def _norm_key(path_str: str) -> str:
    return os.path.normcase(os.path.normpath(str(path_str)))


def _same_file(a: Path, b: Path) -> bool:
    try:
        if a.resolve() == b.resolve():
            return True
    except OSError:
        pass
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def _json_safe(value: Any) -> Any:
    """Convert numpy/Path/tuple structures to strict JSON-serializable Python values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"Session metadata contains non-finite float: {value!r}")
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        if not np.isfinite(val):
            raise ValueError(f"Session metadata contains non-finite float: {val!r}")
        return val
    if isinstance(value, np.ndarray):
        return [_json_safe(x) for x in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(x) for x in value]
    raise TypeError(f"Unsupported value in session metadata: {type(value).__name__}")


def _dumps_strict(obj: Any) -> str:
    return json.dumps(_json_safe(obj), allow_nan=False)


def _read_text_node(group: h5py.Group, name: str, default: str | None = None) -> str | None:
    if name in group:
        ds = group[name]
        if isinstance(ds, h5py.Dataset):
            raw = ds[()]
            return str(decode_val(raw))
    if name in group.attrs:
        return decode_attr_str(group.attrs[name])
    return default


def _write_text_dataset(group: h5py.Group, name: str, text: str) -> None:
    group.create_dataset(name, data=text, dtype=_UTF8_DTYPE)


# ---------------------------------------------------------------------------
# Serialization helpers for per-scan dataclasses
# ---------------------------------------------------------------------------

def _serialize_roi_record(record: ROIRecord | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return {
        "version": int(record.version),
        "convention": str(record.convention),
        "mode": str(record.mode),
        "detector_shape": [int(record.detector_shape[0]), int(record.detector_shape[1])],
        "frame_count": int(record.frame_count),
        "bounds": [[float(v) for v in box] for box in record.bounds],
        "source_path": str(record.source_path),
    }


def _deserialize_roi_record(data: Mapping[str, Any] | None, *, scan_file_path: str) -> ROIRecord | None:
    if not data:
        return None
    det_shape = data["detector_shape"]
    bounds = tuple(tuple(float(v) for v in box) for box in data["bounds"])
    # Bind source_path to the scan's active key so tracked ROIs validate cleanly
    # even after the original raw measurement file has been moved or deleted.
    source_path = scan_file_path or str(data.get("source_path") or "")
    return ROIRecord(
        mode=str(data["mode"]),
        detector_shape=(int(det_shape[0]), int(det_shape[1])),
        frame_count=int(data["frame_count"]),
        bounds=bounds,
        source_path=source_path,
        version=int(data.get("version", 1)),
        convention=str(data.get("convention", ROI_CONVENTION)),
    )


def _serialize_reduction_params(params: ReductionParams | None) -> dict[str, Any] | None:
    if params is None:
        return None
    return {
        "theta_offset_deg": float(params.theta_offset_deg),
        "wavelength_resolution": float(params.wavelength_resolution),
        "distance_s1_mm": float(params.distance_s1_mm),
        "distance_s2_mm": float(params.distance_s2_mm),
        "subtract_background": bool(params.subtract_background),
        "bkg_x_bounds": None if params.bkg_x_bounds is None else [float(params.bkg_x_bounds[0]), float(params.bkg_x_bounds[1])],
        "bkg_roi_bounds": None if params.bkg_roi_bounds is None else [float(v) for v in params.bkg_roi_bounds],
        "bkg_skip_qz": float(params.bkg_skip_qz),
        "curvature_rad": float(params.curvature_rad),
        "overillumination": bool(params.overillumination),
        "sample_length_mm": float(params.sample_length_mm),
        "show_overillumination_curve": bool(params.show_overillumination_curve),
        "use_scale_factor": bool(params.use_scale_factor),
        "scale_factor": float(params.scale_factor),
        "resolution_mode": str(params.resolution_mode),
        "include_resolution": bool(params.include_resolution),
        "skip_left": int(params.skip_left),
        "skip_right": int(params.skip_right),
        "remove_zeros": bool(params.remove_zeros),
    }


def _deserialize_reduction_params(data: Mapping[str, Any] | None) -> ReductionParams | None:
    if not data:
        return None
    defaults = ReductionParams()
    bkg_x = data.get("bkg_x_bounds")
    bkg_roi = data.get("bkg_roi_bounds")
    res_mode = str(data.get("resolution_mode", defaults.resolution_mode))
    if res_mode not in ("pysared", "sared"):
        res_mode = defaults.resolution_mode
    return ReductionParams(
        theta_offset_deg=float(data.get("theta_offset_deg", defaults.theta_offset_deg)),
        wavelength_resolution=float(data.get("wavelength_resolution", defaults.wavelength_resolution)),
        distance_s1_mm=float(data.get("distance_s1_mm", defaults.distance_s1_mm)),
        distance_s2_mm=float(data.get("distance_s2_mm", defaults.distance_s2_mm)),
        subtract_background=bool(data.get("subtract_background", defaults.subtract_background)),
        bkg_x_bounds=None if bkg_x is None else (float(bkg_x[0]), float(bkg_x[1])),
        bkg_roi_bounds=None if bkg_roi is None else (float(bkg_roi[0]), float(bkg_roi[1]), float(bkg_roi[2]), float(bkg_roi[3])),
        bkg_skip_qz=float(data.get("bkg_skip_qz", defaults.bkg_skip_qz)),
        curvature_rad=float(data.get("curvature_rad", defaults.curvature_rad)),
        overillumination=bool(data.get("overillumination", defaults.overillumination)),
        sample_length_mm=float(data.get("sample_length_mm", defaults.sample_length_mm)),
        show_overillumination_curve=bool(data.get("show_overillumination_curve", defaults.show_overillumination_curve)),
        use_scale_factor=bool(data.get("use_scale_factor", defaults.use_scale_factor)),
        scale_factor=float(data.get("scale_factor", defaults.scale_factor)),
        resolution_mode=res_mode,  # type: ignore[arg-type]
        include_resolution=bool(data.get("include_resolution", defaults.include_resolution)),
        skip_left=int(data.get("skip_left", defaults.skip_left)),
        skip_right=int(data.get("skip_right", defaults.skip_right)),
        remove_zeros=bool(data.get("remove_zeros", defaults.remove_zeros)),
    )


def _serialize_transmitted_beam_fit(fit: TransmittedBeamFit | None) -> dict[str, Any] | None:
    if fit is None:
        return None
    return {
        "slope_px_per_deg": float(fit.slope_px_per_deg),
        "intercept_px": float(fit.intercept_px),
        "rms_px": float(fit.rms_px),
        "frames": [int(x) for x in np.asarray(fit.frames).tolist()],
        "positions_px": [float(x) for x in np.asarray(fit.positions_px).tolist()],
        "tth": [float(x) for x in np.asarray(fit.tth).tolist()],
        "min_tth_used": None if fit.min_tth_used is None else float(fit.min_tth_used),
        "max_tth_used": None if fit.max_tth_used is None else float(fit.max_tth_used),
        "excluded_low_tth": int(fit.excluded_low_tth),
        "excluded_edge": int(fit.excluded_edge),
        "detected_edge_px": None if fit.detected_edge_px is None else float(fit.detected_edge_px),
    }


def _deserialize_transmitted_beam_fit(data: Mapping[str, Any] | None) -> TransmittedBeamFit | None:
    if not data:
        return None
    return TransmittedBeamFit(
        slope_px_per_deg=float(data["slope_px_per_deg"]),
        intercept_px=float(data["intercept_px"]),
        rms_px=float(data["rms_px"]),
        frames=np.asarray(data["frames"], dtype=int),
        positions_px=np.asarray(data["positions_px"], dtype=float),
        tth=np.asarray(data["tth"], dtype=float),
        min_tth_used=None if data.get("min_tth_used") is None else float(data["min_tth_used"]),
        max_tth_used=None if data.get("max_tth_used") is None else float(data["max_tth_used"]),
        excluded_low_tth=int(data.get("excluded_low_tth", 0)),
        excluded_edge=int(data.get("excluded_edge", 0)),
        detected_edge_px=None if data.get("detected_edge_px") is None else float(data["detected_edge_px"]),
    )


def _serialize_angle_calibration(cal: AngleCalibration | None) -> dict[str, Any] | None:
    if cal is None:
        return None
    return {
        "deg_per_pixel": float(cal.deg_per_pixel),
        "x0": float(cal.x0),
        "sign": int(cal.sign),
        "fit": _serialize_transmitted_beam_fit(cal.fit),
        "deg_per_pixel_source": str(cal.deg_per_pixel_source),
        "x0_source": str(cal.x0_source),
        "fit_y_rows": None if cal.fit_y_rows is None else [int(cal.fit_y_rows[0]), int(cal.fit_y_rows[1])],
        "mode": str(cal.mode),
        "sample_detector_distance_mm": float(cal.sample_detector_distance_mm),
        "detector_width_mm": float(cal.detector_width_mm),
    }


def _deserialize_angle_calibration(data: Mapping[str, Any] | None) -> AngleCalibration | None:
    if not data:
        return None
    fit_y = data.get("fit_y_rows")
    source = str(data.get("deg_per_pixel_source", "transmitted-beam fit"))
    if source == "direct-beam fit":
        source = "transmitted-beam fit"
    # AngleCalibration normalizes legacy mode="direct_beam" to "transmitted_beam".
    return AngleCalibration(
        deg_per_pixel=float(data["deg_per_pixel"]),
        x0=float(data["x0"]),
        sign=int(data["sign"]),
        fit=_deserialize_transmitted_beam_fit(data.get("fit")),
        deg_per_pixel_source=source,
        x0_source=str(data.get("x0_source", "specular peak")),
        fit_y_rows=None if fit_y is None else (int(fit_y[0]), int(fit_y[1])),
        mode=str(data.get("mode", "transmitted_beam")),  # type: ignore[arg-type]
        sample_detector_distance_mm=float(data.get("sample_detector_distance_mm", 2500.0)),
        detector_width_mm=float(data.get("detector_width_mm", 300.0)),
    )


def _serialize_pysared_summary(summary: PySAredSummary | None) -> dict[str, Any] | None:
    if summary is None:
        return None
    return {
        "summary_path": str(summary.summary_path),
        "generated": str(summary.generated),
        "input_file": str(summary.input_file),
        "reduction_mode": str(summary.reduction_mode),
        "unpack_mode": str(summary.unpack_mode),
        "user_confirmed": summary.user_confirmed,
        "component_order": list(summary.component_order),
        "raw_detector_frames": summary.raw_detector_frames,
        "nomad_total_steps": summary.nomad_total_steps,
        "detected_components": summary.detected_components,
        "detection_reason": str(summary.detection_reason),
        "points_per_component": {str(k): int(v) for k, v in summary.points_per_component.items()},
        "monitor_source": str(summary.monitor_source),
        "output_files": list(summary.output_files),
        "wavelength": summary.wavelength,
        "wavelength_resolution": summary.wavelength_resolution,
        "distance_s1_mm": summary.distance_s1_mm,
        "distance_s2_mm": summary.distance_s2_mm,
        "distance_sample_detector_mm": summary.distance_sample_detector_mm,
        "theta_offset_deg": summary.theta_offset_deg,
        "export_angle": summary.export_angle,
        "add_resolution_column": summary.add_resolution_column,
        "original_sared_resolution": summary.original_sared_resolution,
        "remove_zeros": summary.remove_zeros,
        "corrections": {str(k): str(v) for k, v in summary.corrections.items()},
        "roi_settings": {str(k): str(v) for k, v in summary.roi_settings.items()},
        "slit_values": {str(k): str(v) for k, v in summary.slit_values.items()},
        "component_stats": {
            str(ck): {str(k): str(v) for k, v in cv.items()}
            for ck, cv in summary.component_stats.items()
        },
    }


def _deserialize_pysared_summary(data: Mapping[str, Any] | None, raw_text: str) -> PySAredSummary | None:
    if not data:
        return None
    return PySAredSummary(
        summary_path=str(data.get("summary_path", "")),
        generated=str(data.get("generated", "")),
        input_file=str(data.get("input_file", "")),
        reduction_mode=str(data.get("reduction_mode", "")),
        unpack_mode=str(data.get("unpack_mode", "")),
        user_confirmed=data.get("user_confirmed"),
        component_order=[str(x) for x in data.get("component_order", [])],
        raw_detector_frames=data.get("raw_detector_frames"),
        nomad_total_steps=data.get("nomad_total_steps"),
        detected_components=data.get("detected_components"),
        detection_reason=str(data.get("detection_reason", "")),
        points_per_component={str(k): int(v) for k, v in (data.get("points_per_component") or {}).items()},
        monitor_source=str(data.get("monitor_source", "")),
        output_files=[str(x) for x in data.get("output_files", [])],
        wavelength=data.get("wavelength"),
        wavelength_resolution=data.get("wavelength_resolution"),
        distance_s1_mm=data.get("distance_s1_mm"),
        distance_s2_mm=data.get("distance_s2_mm"),
        distance_sample_detector_mm=data.get("distance_sample_detector_mm"),
        theta_offset_deg=data.get("theta_offset_deg"),
        export_angle=data.get("export_angle"),
        add_resolution_column=data.get("add_resolution_column"),
        original_sared_resolution=data.get("original_sared_resolution"),
        remove_zeros=data.get("remove_zeros"),
        corrections={str(k): str(v) for k, v in (data.get("corrections") or {}).items()},
        roi_settings={str(k): str(v) for k, v in (data.get("roi_settings") or {}).items()},
        slit_values={str(k): str(v) for k, v in (data.get("slit_values") or {}).items()},
        component_stats={
            str(ck): {str(k): str(v) for k, v in cv.items()}
            for ck, cv in (data.get("component_stats") or {}).items()
        },
        raw_text=raw_text,
    )


def _write_reduced_scan(scan_grp: h5py.Group, scan: ScanData) -> None:
    info = scan.reduced_info
    if info is None:
        raise ValueError(f"Reduced scan '{scan.file_path}' is missing reduced_info metadata.")

    red_grp = scan_grp.create_group("reduced")
    ch_root = red_grp.create_group("channels")

    channel_entries: list[dict[str, Any]] = []
    for idx, (ch_key, ch_data) in enumerate(info.channels.items()):
        ch_group_name = f"ch_{idx:02d}"
        ch_grp = ch_root.create_group(ch_group_name)
        ch_grp.create_dataset(
            "angle", data=np.asarray(ch_data.angle, dtype=np.float64), compression="gzip"
        )
        ch_grp.create_dataset(
            "intensity", data=np.asarray(ch_data.intensity, dtype=np.float64), compression="gzip"
        )
        ch_grp.create_dataset(
            "uncertainty", data=np.asarray(ch_data.uncertainty, dtype=np.float64), compression="gzip"
        )
        if ch_data.resolution is not None:
            ch_grp.create_dataset(
                "resolution",
                data=np.asarray(ch_data.resolution, dtype=np.float64),
                compression="gzip",
            )
        if ch_data.qz is not None:
            ch_grp.create_dataset(
                "qz", data=np.asarray(ch_data.qz, dtype=np.float64), compression="gzip"
            )
        if ch_data.theta_deg is not None:
            ch_grp.create_dataset(
                "theta_deg", data=np.asarray(ch_data.theta_deg, dtype=np.float64), compression="gzip"
            )
        channel_entries.append(
            {
                "key": str(ch_key),
                "group_name": ch_group_name,
                "channel": ch_data.channel,
                "source_path": str(ch_data.source_path),
                "angle_mode": str(ch_data.angle_mode),
                "has_resolution": ch_data.resolution is not None,
                "has_qz": ch_data.qz is not None,
                "has_theta_deg": ch_data.theta_deg is not None,
            }
        )

    red_meta = {
        "base_name": str(info.base_name),
        "mode": str(info.mode),
        "db_tag": str(info.db_tag),
        "angle_mode": str(info.angle_mode),
        "angle_mode_source": str(info.angle_mode_source),
        "wavelength": info.wavelength,
        "summary_path": str(info.summary_path),
        "group_key": None if info.group_key is None else [str(x) for x in info.group_key],
        "channels": channel_entries,
        "summary": _serialize_pysared_summary(info.summary),
    }
    _write_text_dataset(red_grp, "meta_json", _dumps_strict(red_meta))
    if info.summary is not None:
        _write_text_dataset(red_grp, "summary_raw_text", info.summary.raw_text)


def _read_reduced_scan(scan_grp: h5py.Group, *, scan_key: str) -> ScanData:
    if "reduced" not in scan_grp or not isinstance(scan_grp["reduced"], h5py.Group):
        raise ValueError(f"Session scan '{scan_grp.name}' is missing reduced data group.")
    red_grp = scan_grp["reduced"]
    raw_meta = _read_text_node(red_grp, "meta_json")
    if raw_meta is None:
        raise ValueError(f"Session scan '{scan_grp.name}' is missing reduced meta_json.")
    red_meta = json.loads(raw_meta)

    summary_text = _read_text_node(red_grp, "summary_raw_text", "") or ""
    summary = _deserialize_pysared_summary(red_meta.get("summary"), summary_text)

    wavelength = red_meta.get("wavelength")
    eff_wavelength = (
        float(wavelength)
        if wavelength is not None and float(wavelength) > 0.0
        else DEFAULT_REDUCED_WAVELENGTH
    )

    ch_root = red_grp["channels"]
    channels: dict[str, ReducedChannelData] = {}
    for entry in red_meta.get("channels", []):
        ch_grp = ch_root[entry["group_name"]]
        angle = np.asarray(ch_grp["angle"][()], dtype=float)
        intensity = np.asarray(ch_grp["intensity"][()], dtype=float)
        uncertainty = np.asarray(ch_grp["uncertainty"][()], dtype=float)
        resolution = (
            np.asarray(ch_grp["resolution"][()], dtype=float)
            if "resolution" in ch_grp
            else None
        )
        angle_mode = str(entry.get("angle_mode") or red_meta.get("angle_mode") or "Qz")
        if "qz" in ch_grp and "theta_deg" in ch_grp:
            qz = np.asarray(ch_grp["qz"][()], dtype=float)
            theta_deg = np.asarray(ch_grp["theta_deg"][()], dtype=float)
        else:
            qz, theta_deg = _convert_angles(angle, angle_mode, eff_wavelength)
        ch_obj = ReducedChannelData(
            channel=entry.get("channel"),
            source_path=str(entry.get("source_path", "")),
            angle=angle,
            intensity=intensity,
            uncertainty=uncertainty,
            resolution=resolution,
            angle_mode=angle_mode,
            qz=qz,
            theta_deg=theta_deg,
        )
        channels[str(entry["key"])] = ch_obj

    gkey_raw = red_meta.get("group_key")
    group_key = (
        (str(gkey_raw[0]), str(gkey_raw[1]), str(gkey_raw[2]), str(gkey_raw[3]))
        if isinstance(gkey_raw, list) and len(gkey_raw) == 4
        else None
    )

    info = ReducedScanInfo(
        base_name=str(red_meta.get("base_name", "")),
        mode=str(red_meta.get("mode", "SFM")),
        db_tag=str(red_meta.get("db_tag", "")),
        angle_mode=str(red_meta.get("angle_mode", "Qz")),
        angle_mode_source=str(red_meta.get("angle_mode_source", "default (Qz)")),
        wavelength=None if wavelength is None else float(wavelength),
        channels=channels,
        summary=summary,
        summary_path=str(red_meta.get("summary_path", "")),
        group_key=group_key,
    )
    return _build_scan_from_reduced_info(info, file_path=scan_key)


def _find_open_reader(
    scan: ScanData,
    readers: Mapping[str, NexusReader] | None,
) -> NexusReader | None:
    if not readers:
        return None
    direct = readers.get(scan.file_path)
    if direct is not None and direct._file is not None:
        return direct
    target_norm = _norm_key(scan.file_path)
    for k, r in readers.items():
        if r is not None and r._file is not None and _norm_key(k) == target_norm:
            return r
    return None


def _copy_nexus_tree(src_root: h5py.Group, dst_nexus: h5py.Group) -> None:
    """Losslessly copy an HDF5 NeXus hierarchy preserving chunking & gzip compression."""
    for attr_k, attr_v in src_root.attrs.items():
        dst_nexus.attrs[attr_k] = attr_v
    for child_name in src_root.keys():
        src_root.copy(child_name, dst_nexus, name=child_name)


def _collect_guarded_sources(
    scans: Sequence[ScanData],
    source_paths: Iterable[Path | str],
    target: Path,
) -> list[str]:
    """Collect every read-only source path that must never be overwritten.

    Existing verified ``.pysaview.h5`` session files matching ``target`` are
    exempted so saving in-place over an open session file is allowed, whereas
    every raw measurement file (``.nxs``, ``.dat``, ``.txt``, plain ``.h5``,
    or any non-session HDF5 file) remains strictly guarded.
    """
    raw_candidates: list[str] = []
    for scan in scans:
        for p in scan.all_source_paths():
            if p and p not in raw_candidates:
                raw_candidates.append(str(p))
    for p in source_paths:
        if p:
            sp = str(p)
            if sp not in raw_candidates:
                raw_candidates.append(sp)

    target_is_session = is_session_extension(target)
    guarded: list[str] = []
    for candidate in raw_candidates:
        cand_path = Path(candidate)
        if (
            target_is_session
            and is_session_extension(cand_path)
            and _same_file(cand_path, target)
            and (not cand_path.exists() or _has_session_version_attr(cand_path))
        ):
            continue
        guarded.append(candidate)
    return guarded


def save_session(
    target_path: Path | str,
    scans: Sequence[ScanData],
    *,
    checked_keys: Sequence[str] = (),
    active_key: str | None = None,
    view_state: Mapping[str, Any] | None = None,
    readers: dict[str, NexusReader] | None = None,
    source_paths: Iterable[Path | str] = (),
    original_import_folder: str = "",
) -> Path:
    """Save a self-contained, compressed ``.pysaview.h5`` session file atomically.

    - Validates ``target_path`` via :func:`validate_output_path` with
      ``allow_session=True`` so raw measurement files (``.nxs``, ``.dat``,
      ``.txt``, plain ``.h5``/``.hdf5``) can never be overwritten.
    - Writes the complete HDF5 archive to a sibling temporary file first, then
      replaces ``target_path`` via :func:`os.replace`.
    - When overwriting an existing ``.pysaview.h5`` file whose handles are open
      in ``readers`` (e.g. saving in-place on Windows), all embedded raw NeXus
      trees are copied from the open read-only handles into the temp file FIRST;
      only after the temp file is flushed and closed are handles pointing to
      ``target_path`` closed, ``target_path`` replaced, and those ``NexusReader``
      instances reopened read-only in-place at their updated ``root_group``.
      Callers with background HDF5 threads reading ``target_path`` (such as
      ``OffSpecularThread``) should cancel/wait for them before calling
      ``save_session`` in-place.
    """
    target = Path(target_path)
    guarded_sources = _collect_guarded_sources(scans, source_paths, target)
    target = validate_output_path(target, guarded_sources, allow_session=True)
    if not is_session_extension(target):
        raise ValueError(
            f"Save pySAview sessions to a '{SESSION_EXTENSION}' file (got '{target.name}')."
        )
    if target.exists() and h5py.is_hdf5(target) and not _has_session_version_attr(target):
        raise ValueError(
            "Refusing to overwrite an existing non-session HDF5/NeXus file."
        )
    if not target.parent.is_dir():
        raise FileNotFoundError(f"Destination directory does not exist: {target.parent}")

    # Validate view_state JSON up front (allow_nan=False) before touching disk.
    view_state_json = _dumps_strict(dict(view_state or {}))

    # Map scan keys -> scan IDs, preserving checked ordering.
    scan_ids: list[str] = [f"scan_{idx:03d}" for idx in range(len(scans))]
    key_to_id: dict[str, str] = {}
    norm_to_id: dict[str, str] = {}
    scan_by_key: dict[str, ScanData] = {}
    for scan_id, scan in zip(scan_ids, scans):
        key_to_id.setdefault(scan.file_path, scan_id)
        norm_to_id.setdefault(_norm_key(scan.file_path), scan_id)
        scan_by_key[scan.file_path] = scan

    def _resolve_scan_id(key: str | None) -> str | None:
        if not key:
            return None
        if key in key_to_id:
            return key_to_id[key]
        return norm_to_id.get(_norm_key(key))

    checked_scan_ids: list[str] = []
    for ck in checked_keys:
        sid = _resolve_scan_id(ck)
        if sid is not None and sid not in checked_scan_ids:
            checked_scan_ids.append(sid)
    checked_id_set = set(checked_scan_ids)
    active_scan_id = _resolve_scan_id(active_key) or ""

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=".tmp.h5",
        dir=str(target.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    new_scan_groups: dict[str, str] = {}
    new_scan_group_by_id: dict[int, str] = {}
    try:
        with h5py.File(tmp_path, "w") as out_f:
            out_f.attrs["pysaview_session_version"] = int(SESSION_VERSION)
            out_f.attrs["format"] = SESSION_FORMAT
            out_f.attrs["saved_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            out_f.attrs["original_import_folder"] = str(original_import_folder or "")
            out_f.attrs["active_scan_id"] = active_scan_id
            out_f.attrs["checked_scan_ids"] = _dumps_strict(checked_scan_ids)
            out_f.attrs["scan_order"] = _dumps_strict(scan_ids)
            out_f.attrs["view_state_json"] = view_state_json

            scans_grp = out_f.create_group("scans")

            for scan_id, scan in zip(scan_ids, scans):
                scan_grp = scans_grp.create_group(scan_id)
                meta = {
                    "scan_id": scan_id,
                    "file_path": str(scan.file_path),
                    "display_name": str(scan.display_name),
                    "is_reduced": bool(scan.is_reduced),
                    "source_files": [str(p) for p in scan.source_files],
                    "checked": scan_id in checked_id_set,
                    "working_detector_roi": (
                        None
                        if scan.working_detector_roi is None
                        else [float(v) for v in scan.working_detector_roi]
                    ),
                    "working_roi_record": _serialize_roi_record(scan.working_roi_record),
                    "reduction_params": _serialize_reduction_params(scan.reduction_params),
                    "angle_calibration": _serialize_angle_calibration(scan.angle_calibration),
                }
                _write_text_dataset(scan_grp, "meta_json", _dumps_strict(meta))

                if scan.is_reduced:
                    _write_reduced_scan(scan_grp, scan)
                else:
                    open_reader = _find_open_reader(scan, readers)
                    owned_reader: NexusReader | None = None
                    try:
                        if open_reader is not None:
                            src_root = open_reader.root
                        else:
                            backing = scan.hdf5_backing_path
                            if not backing or not Path(backing).is_file():
                                raise FileNotFoundError(
                                    f"Cannot embed raw NeXus scan '{scan.file_path}': "
                                    "backing HDF5 file is unavailable and no open reader was provided."
                                )
                            owned_reader = NexusReader(
                                backing,
                                root_group=scan.nexus_root_group or "/",
                            )
                            src_root = owned_reader.root

                        nexus_grp = scan_grp.create_group("nexus")
                        _copy_nexus_tree(src_root, nexus_grp)
                    finally:
                        if owned_reader is not None:
                            owned_reader.close()

                    group_path = f"/scans/{scan_id}/nexus"
                    new_scan_groups.setdefault(scan.file_path, group_path)
                    new_scan_group_by_id[id(scan)] = group_path

                    has_custom_roi = (
                        scan.working_detector_roi is not None
                        or scan.working_roi_record is not None
                        or abs(float(scan.reduction_params.curvature_rad)) > 0.0
                    )
                    if has_custom_roi and "ROI_Counts" in scan.variables:
                        scan_grp.create_dataset(
                            "working_roi_counts",
                            data=np.asarray(scan.variables["ROI_Counts"].data, dtype=np.float64),
                            compression="gzip",
                        )
                    if scan.working_bkg_counts is not None:
                        scan_grp.create_dataset(
                            "working_bkg_counts",
                            data=np.asarray(scan.working_bkg_counts, dtype=np.float64),
                            compression="gzip",
                        )

        # Temp file is completely written and closed. If saving in-place over
        # an open .pysaview.h5 file (critical on Windows), release open handles
        # to target, atomically replace target, and reopen handles in-place.
        closed_readers: list[tuple[str, NexusReader, Path, str]] = []
        seen_reader_ids: set[int] = set()
        if target.exists() and readers:
            for rkey, reader in list(readers.items()):
                if reader is None or reader._file is None or id(reader) in seen_reader_ids:
                    continue
                if _same_file(reader.path, target):
                    seen_reader_ids.add(id(reader))
                    closed_readers.append((rkey, reader, reader.path, reader.root_group))
            for _, reader, _, _ in closed_readers:
                reader.close()

        # Track session-backed scans so Save / Save As keeps nexus_source_path & nexus_root_group synced.
        session_backed_scans = [
            s for s in scans
            if not s.is_reduced and s.nexus_source_path and (
                _same_file(Path(s.nexus_source_path), target) or is_session_extension(s.nexus_source_path)
            )
        ]

        try:
            os.replace(tmp_path, target)
        except BaseException:
            # Restore original read-only handles if replace failed.
            for _, reader, old_path, old_root in closed_readers:
                try:
                    reader.reopen(old_path, root_group=old_root)
                except Exception:
                    pass
            raise

        resolved_target = target.resolve()

        def _lookup_new_group(key: str) -> str | None:
            ng = new_scan_groups.get(key)
            if ng is not None:
                return ng
            norm_k = _norm_key(key)
            for sk, grp in new_scan_groups.items():
                if _norm_key(sk) == norm_k:
                    return grp
            return None

        rebound_reader_ids: set[int] = set()
        for rkey, reader, _, _ in closed_readers:
            new_group = _lookup_new_group(rkey)
            if new_group is not None:
                reader.reopen(resolved_target, root_group=new_group)
                rebound_reader_ids.add(id(reader))
        # On Save Session As, also rebind live readers that were backed by a previous session file
        # so the old session file handle is released cleanly.
        if readers:
            for rkey, reader in list(readers.items()):
                if reader is None or id(reader) in rebound_reader_ids:
                    continue
                if is_session_extension(reader.path):
                    new_group = _lookup_new_group(rkey)
                    if new_group is not None:
                        reader.reopen(resolved_target, root_group=new_group)
                        rebound_reader_ids.add(id(reader))
        for s in session_backed_scans:
            ng = new_scan_group_by_id.get(id(s)) or _lookup_new_group(s.file_path)
            if ng is not None:
                s.nexus_source_path = str(resolved_target)
                s.nexus_root_group = ng

        return resolved_target
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_session(session_path: Path | str) -> SessionPayload:
    """Load a self-contained ``.pysaview.h5`` session file strictly read-only.

    Reconstructs every embedded raw NeXus scan (opening a lazy read-only
    :class:`NexusReader` rooted at ``/scans/scan_XXX/nexus``) and every
    pre-reduced pySAred scan without requiring any external measurement files.
    ``original_import_folder`` is returned as informational metadata only and is
    never scanned or auto-linked.
    """
    resolved = Path(session_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Session file not found: {resolved}")

    try:
        handle = _open_h5_readonly(resolved)
    except OSError as exc:
        raise ValueError(f"'{resolved.name}' is not a valid HDF5 session file.") from exc

    scans: list[ScanData] = []
    readers: dict[str, NexusReader] = {}
    checked_keys: list[str] = []
    id_to_key: dict[str, str] = {}
    used_keys: set[str] = set()

    try:
        with handle as f:
            if "pysaview_session_version" not in f.attrs:
                raise ValueError(
                    f"'{resolved.name}' is not a pySAview session file (missing pysaview_session_version)."
                )
            raw_ver = decode_val(f.attrs["pysaview_session_version"])
            try:
                version = int(raw_ver)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid session version in '{resolved.name}': {raw_ver!r}") from exc
            if version != SESSION_VERSION:
                raise ValueError(
                    f"Unsupported pySAview session version {version} in '{resolved.name}' "
                    f"(supported version: {SESSION_VERSION})."
                )
            fmt = decode_attr_str(f.attrs.get("format", SESSION_FORMAT))
            if fmt and fmt != SESSION_FORMAT:
                raise ValueError(f"Unrecognized session format '{fmt}' in '{resolved.name}'.")

            original_import_folder = decode_attr_str(f.attrs.get("original_import_folder", ""))
            active_scan_id = decode_attr_str(f.attrs.get("active_scan_id", ""))
            checked_raw = decode_attr_str(f.attrs.get("checked_scan_ids", "[]"))
            checked_scan_ids: list[str] = list(json.loads(checked_raw)) if checked_raw else []
            view_state_raw = decode_attr_str(f.attrs.get("view_state_json", "{}"))
            view_state = json.loads(view_state_raw) if view_state_raw else {}
            if not isinstance(view_state, dict):
                raise ValueError("Session view_state_json must decode to a JSON object.")

            scans_grp = f.get("scans")
            if scans_grp is None or not isinstance(scans_grp, h5py.Group):
                scan_ids: list[str] = []
            elif "scan_order" in f.attrs:
                scan_ids = [
                    str(sid)
                    for sid in json.loads(decode_attr_str(f.attrs["scan_order"]))
                    if str(sid) in scans_grp
                ]
            else:
                scan_ids = sorted(scans_grp.keys())

            for scan_id in scan_ids:
                scan_grp = scans_grp[scan_id]
                if not isinstance(scan_grp, h5py.Group):
                    continue
                meta_text = _read_text_node(scan_grp, "meta_json")
                if meta_text is None:
                    raise ValueError(f"Session scan '{scan_id}' is missing meta_json.")
                meta = json.loads(meta_text)

                orig_path = str(meta.get("file_path") or "")
                if orig_path and orig_path not in used_keys:
                    scan_key = orig_path
                else:
                    base_key = orig_path or str(resolved)
                    scan_key = f"{base_key}#{scan_id}"
                    suffix = 2
                    while scan_key in used_keys:
                        scan_key = f"{base_key}#{scan_id}_{suffix}"
                        suffix += 1
                used_keys.add(scan_key)

                red_params = _deserialize_reduction_params(meta.get("reduction_params"))
                angle_cal = _deserialize_angle_calibration(meta.get("angle_calibration"))

                if bool(meta.get("is_reduced")):
                    scan = _read_reduced_scan(scan_grp, scan_key=scan_key)
                    if meta.get("display_name"):
                        scan.display_name = str(meta["display_name"])
                    if meta.get("source_files"):
                        scan.source_files = [str(p) for p in meta["source_files"]]
                    if red_params is not None:
                        scan.reduction_params = red_params
                    if angle_cal is not None:
                        scan.angle_calibration = angle_cal
                else:
                    root_group = f"/scans/{scan_id}/nexus"
                    reader = NexusReader(resolved, root_group=root_group)
                    readers[scan_key] = reader

                    has_saved_working_counts = (
                        "working_roi_counts" in scan_grp
                        and isinstance(scan_grp["working_roi_counts"], h5py.Dataset)
                    )
                    scan = reader.parse_scan(compute_roi=not has_saved_working_counts)
                    scan.file_path = scan_key
                    scan.display_name = str(meta.get("display_name") or "")
                    scan.source_files = [str(p) for p in (meta.get("source_files") or [])]
                    scan.nexus_root_group = root_group
                    scan.nexus_source_path = str(resolved)

                    w_roi_raw = meta.get("working_detector_roi")
                    if isinstance(w_roi_raw, (list, tuple)) and len(w_roi_raw) == 4:
                        scan.working_detector_roi = (
                            float(w_roi_raw[0]),
                            float(w_roi_raw[1]),
                            float(w_roi_raw[2]),
                            float(w_roi_raw[3]),
                        )

                    roi_record = _deserialize_roi_record(
                        meta.get("working_roi_record"),
                        scan_file_path=scan_key,
                    )
                    if roi_record is not None:
                        if scan.detector_shape is not None:
                            roi_record.validate_scan(scan.detector_shape, scan.file_path)
                        scan.working_roi_record = roi_record

                    if red_params is not None:
                        scan.reduction_params = red_params
                    if angle_cal is not None:
                        scan.angle_calibration = angle_cal

                    roi_counts: np.ndarray | None = None
                    if has_saved_working_counts:
                        roi_counts = np.asarray(scan_grp["working_roi_counts"][()], dtype=float)
                    elif scan.working_roi_record is not None:
                        if scan.working_roi_record.mode == "tracked":
                            roi_counts = reader.compute_per_frame_scan_roi(
                                list(scan.working_roi_record.bounds)
                            )
                        else:
                            roi_counts = reader.compute_full_scan_roi(
                                scan.working_roi_record.bounds[0]
                            )
                    elif scan.working_detector_roi is not None:
                        roi_counts = reader.compute_full_scan_roi(scan.working_detector_roi)

                    if roi_counts is not None:
                        existing_var = scan.variables.get("ROI_Counts")
                        roi_idx = existing_var.index if existing_var is not None else len(scan.variables)
                        scan.variables["ROI_Counts"] = ScanVariable(
                            index=roi_idx,
                            name="ROI_Counts",
                            label="User ROI",
                            unit="counts",
                            property="Integrated ROI",
                            axis=0,
                            is_scanned=False,
                            data=roi_counts,
                        )

                    if (
                        "working_bkg_counts" in scan_grp
                        and isinstance(scan_grp["working_bkg_counts"], h5py.Dataset)
                    ):
                        scan.working_bkg_counts = np.asarray(
                            scan_grp["working_bkg_counts"][()], dtype=float
                        )

                scans.append(scan)
                id_to_key[scan_id] = scan_key

            for cid in checked_scan_ids:
                mapped = id_to_key.get(str(cid))
                if mapped is not None and mapped not in checked_keys:
                    checked_keys.append(mapped)

            active_key = id_to_key.get(active_scan_id) if active_scan_id else None

            return SessionPayload(
                scans=scans,
                readers=readers,
                checked_keys=checked_keys,
                active_key=active_key,
                view_state=view_state,
                original_import_folder=original_import_folder,
                session_path=str(resolved),
            )
    except BaseException:
        for reader in readers.values():
            try:
                reader.close()
            except Exception:
                pass
        raise
