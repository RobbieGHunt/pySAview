"""Tab-delimited text exports of derived data (never written into source files).

Format: ``#``-prefixed header lines describing the processing, one tab-separated
column-name line, then one tab-separated row per value. Floats are written with
Python's shortest round-trip representation (full precision); missing values
are empty fields and undefined values are ``nan``. Read back with e.g.
``pandas.read_csv(path, sep="\\t", comment="#")``, or ``csv.DictReader`` with
``delimiter="\\t"`` over the lines that do not start with ``#``. Spreadsheet
and plotting programs import it as tab-separated text.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
import os
from pathlib import Path

import numpy as np

from pySAview.core.reduction.overillumination import extract_slit_widths
from pySAview.core.reduction.polarization import (
    CANONICAL_POLARIZATION_ORDER,
    canonical_pol_tag,
)
from pySAview.core.source_safety import validate_output_path


def _field(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return repr(value) if np.isfinite(value) else ("nan" if np.isnan(value) else repr(value))
    return " ".join(str(value).split())  # no tabs/newlines inside a field


def _header_line(text: str) -> str:
    return "# " + " ".join(str(text).split())


def write_table(path, header: Sequence[str], columns: Sequence[str], rows: Iterable[Sequence],
                source_paths: Iterable[str] = ()) -> int:
    """Write a tab-delimited table after the source-file guard; returns the number of rows."""
    target = validate_output_path(path, [p for p in source_paths if p])
    count = 0
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(_header_line(f"pySAview export, {datetime.now().isoformat(timespec='seconds')}") + "\n")
        for line in header:
            handle.write(_header_line(line) + "\n")
        handle.write("\t".join(_field(c) for c in columns) + "\n")
        for row in rows:
            handle.write("\t".join(_field(v) for v in row) + "\n")
            count += 1
    return count


def _units(label: str, units: str | None) -> str:
    return f"{label} ({units})" if units else label


def reflectivity_table(curves, x_label: str, y_label: str, status: str, warnings: Sequence[str]):
    """(header, columns, rows) for the plotted Scan Charts curves (unshifted values)."""
    if not curves:
        raise ValueError("No curves available to export.")
    first = curves[0]
    header = [
        "Reflectivity / scan-curve data as plotted in Scan Charts (each scan uses its own ROI).",
        f"Normalization: {first.normalization}",
    ]
    if first.reference_monitor_rate is not None:
        header.append(f"Reference monitor rate: {first.reference_monitor_rate!r} monitor counts/s")
    if first.wavelength is not None:
        header.append(f"Wavelength: {first.wavelength!r} Å")
    header.append(f"Processing: {status}")
    if warnings:
        header.append("Warnings: " + " | ".join(warnings))
    header.append("StdUncertainty is 1σ; LowerBound/UpperBound are the plotted interval at the selected sigma level.")
    header.append("Display offsets (waterfall) and log axes are not applied to these values.")
    for n, c in enumerate(curves, 1):
        red_info = f" | reduction: {c.reduction_summary}" if getattr(c, "reduction_summary", "") else ""
        header.append(f"Curve {n}: {c.dataset_name or 'Default'} | {c.label} | source: {c.source_path} "
                      f"| uncertainty: {c.uncertainty_method}{red_info}")
    has_res = any(getattr(c, "resolution", None) is not None for c in curves)
    res_units = next((getattr(c, "resolution_units", "") for c in curves if getattr(c, "resolution", None) is not None), "")
    columns = ["Dataset", "Curve", "StepIndex", _units(x_label, first.x_units), _units(y_label, first.y_units),
               "StdUncertainty", "LowerBound", "UpperBound"]
    if has_res:
        columns.append(_units("ResolutionSigma", res_units))

    def rows():
        for c in curves:
            name = c.dataset_name or "Default"
            res = getattr(c, "resolution", None)
            for i in range(len(c.x)):
                base = (name, c.label, int(c.indices[i]) if i < len(c.indices) else i,
                        c.x[i], c.y[i],
                        c.y_err[i] if c.y_err is not None and i < len(c.y_err) else None,
                        c.y_lower[i] if c.y_lower is not None else None,
                        c.y_upper[i] if c.y_upper is not None else None)
                if has_res:
                    yield base + (res[i] if res is not None and i < len(res) else None,)
                else:
                    yield base

    return header, columns, rows()


def _safe_dat_stem(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "curve"


def _curve_export_angle(curve, angle_mode: str, wavelength: float) -> np.ndarray:
    """Return angle column for pySAred .dat export in Qz, Degrees, or Radians."""
    native_qz = getattr(curve, "native_qz", None)
    if angle_mode == "Qz" and native_qz is not None and len(native_qz) == len(curve.x):
        return np.asarray(native_qz, dtype=float)
    theta = getattr(curve, "theta_deg", None)
    if theta is not None and len(theta) == len(curve.x):
        th_deg = np.asarray(theta, dtype=float)
        if angle_mode == "Qz":
            return (4.0 * np.pi / float(wavelength)) * np.sin(np.radians(th_deg))
        if angle_mode == "Degrees":
            return th_deg
        if angle_mode == "Radians":
            return np.radians(th_deg)
    # Fallback: derive from curve.x checking explicit degree units before wavelength fallback
    x = np.asarray(curve.x, dtype=float)
    x_units_str = str(getattr(curve, "x_units", "") or "")
    x_units_low = x_units_str.lower()
    if "°" in x_units_str or "deg" in x_units_low:
        x_is_q = False
    elif "Å" in x_units_str or "angstrom" in x_units_low or "1/a" in x_units_low or "a^-1" in x_units_low:
        x_is_q = True
    else:
        x_is_q = getattr(curve, "wavelength", None) is not None
    if angle_mode == "Qz":
        return x if x_is_q else (4.0 * np.pi / float(wavelength)) * np.sin(np.radians(x))
    if angle_mode == "Degrees":
        if not x_is_q:
            return x
        return np.degrees(np.arcsin(np.clip(x * float(wavelength) / (4.0 * np.pi), -1.0, 1.0)))
    if angle_mode == "Radians":
        if not x_is_q:
            return np.radians(x)
        return np.arcsin(np.clip(x * float(wavelength) / (4.0 * np.pi), -1.0, 1.0))
    raise ValueError(f"Unsupported angle mode: {angle_mode!r}")


def _format_number_compact(val: float, digits: int = 8) -> str:
    v = float(val)
    if not np.isfinite(v):
        return str(v)
    rounded = round(v, digits)
    if rounded == 0.0:
        return "0"
    if abs(rounded - round(rounded)) < 1e-12:
        return str(int(round(rounded)))
    return f"{rounded:.{digits}f}".rstrip("0").rstrip(".")


def _format_slit_series_summary(name: str, values) -> str:
    if values is None:
        return f"{name}: unavailable"
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return f"{name}: no finite values"
    if float(np.nanmax(arr)) == float(np.nanmin(arr)):
        return f"{name}: {_format_number_compact(arr[0])} (constant, n={arr.size})"
    return (
        f"{name}: n={arr.size}, "
        f"min={_format_number_compact(np.nanmin(arr))}, "
        f"max={_format_number_compact(np.nanmax(arr))}, "
        f"first={_format_number_compact(arr[0])}, "
        f"last={_format_number_compact(arr[-1])}"
    )


def _pol_sort_key(curve) -> tuple[int, str]:
    tag = canonical_pol_tag(getattr(curve, "spin", None), getattr(curve, "label", ""))
    if tag in CANONICAL_POLARIZATION_ORDER:
        return (CANONICAL_POLARIZATION_ORDER.index(tag), tag)
    return (len(CANONICAL_POLARIZATION_ORDER), getattr(curve, "label", ""))


def _scan_group_key(curve) -> str:
    src = getattr(curve, "source_path", "") or ""
    if src:
        return str(src)
    return str(getattr(curve, "dataset_name", "") or "")


def _clean_export_stem(stem: str) -> str:
    cleaned = stem.strip()
    if cleaned.lower().endswith(" sfm"):
        cleaned = cleaned[:-4].strip()
    if cleaned.endswith("()"):
        cleaned = cleaned[:-2].strip()
    return cleaned or "reduced"


def write_pysared_dat(
    path,
    curves,
    *,
    angle_mode: str = "Qz",
    include_resolution: bool = True,
    remove_zeros: bool = False,
    exclude_negative: bool = True,
    wavelength: float = 5.21,
    source_paths: Iterable[str] = (),
    db_tag: str = "",
    scan_records: list[dict] | None = None,
) -> list[tuple[Path, int]]:
    """Write pySAred / pySAred_EH space-delimited 3- or 4-column ``.dat`` file(s).

    Columns (no header, matching pySAred / pySAred_EH ``f_button_reduceSFM``)::

        angle  Intensity  dIntensity  [Resolution_sigma]

    Polarized curves use canonical pySAred SFM filenames matching
    ``pySAred_EH v1.1.0`` (``{stem}_{pol} ({db_tag}) SFM.dat`` with ``pol`` in
    ``uu``, ``ud``, ``dd``, ``du`` — 2-channel ``u``/``d`` map to ``uu``/``dd``
    and 4-channel analyzer measurements map to ``uu``/``ud``/``dd``/``du``).
    Unpolarized single-curve exports write directly to ``path``. Every output
    path is validated by ``validate_output_path`` before opening.

    If ``scan_records`` is passed as an empty list, it is populated with one
    per-scan metadata dictionary (stem, source_path, exported files, component
    counts) for writing companion ``*_SFM_Data_reduction_summary.txt`` files.
    """
    if angle_mode not in ("Qz", "Degrees", "Radians"):
        raise ValueError(f"Unsupported angle mode: {angle_mode!r}")
    if not curves:
        raise ValueError("No curves available to export.")

    base = Path(path)
    if not base.suffix:
        base = base.with_suffix(".dat")
    sources = [p for p in source_paths if p]
    for c in curves:
        c_src = getattr(c, "source_path", None)
        if c_src:
            sources.append(str(c_src))
    validate_output_path(base, sources)
    base_stem = _clean_export_stem(base.stem)
    written: list[tuple[Path, int]] = []
    used_targets: set[str] = set()
    used_scan_stems: set[str] = set()

    # Group curves by scan so multi-scan overlays produce clean per-scan outputs
    groups: list[tuple[str, list]] = []
    group_map: dict[str, list] = {}
    for curve in curves:
        gkey = _scan_group_key(curve)
        if gkey not in group_map:
            bucket: list = []
            group_map[gkey] = bucket
            groups.append((gkey, bucket))
        group_map[gkey].append(curve)

    multi_scan = len(groups) > 1
    db_clean = str(db_tag or "").strip()

    # Pre-resolve and validate every target path before writing any file
    planned: list[tuple[str, str, list[tuple[Path, str | None, object]]]] = []
    for scan_idx, (gkey, scan_curves) in enumerate(groups):
        ordered_curves = sorted(scan_curves, key=_pol_sort_key)
        if multi_scan:
            per_scan_name = Path(gkey).stem if gkey else f"scan_{scan_idx + 1}"
            raw_scan_stem = f"{base_stem}_{_safe_dat_stem(per_scan_name)}"
            scan_stem = raw_scan_stem
            dup_scan = 2
            while os.path.normcase(scan_stem) in used_scan_stems:
                scan_stem = f"{raw_scan_stem}_{dup_scan}"
                dup_scan += 1
        else:
            scan_stem = base_stem
        used_scan_stems.add(os.path.normcase(scan_stem))

        entries: list[tuple[Path, str | None, object]] = []
        for idx, curve in enumerate(ordered_curves):
            pol_tag = canonical_pol_tag(getattr(curve, "spin", None), getattr(curve, "label", ""))
            if pol_tag is not None:
                candidate = base.with_name(f"{scan_stem}_{pol_tag} ({db_clean}) SFM{base.suffix}")
                if os.path.normcase(str(candidate)) in used_targets:
                    dup_n = idx + 1
                    while True:
                        candidate = base.with_name(
                            f"{scan_stem}_{pol_tag}_{dup_n} ({db_clean}) SFM{base.suffix}"
                        )
                        if os.path.normcase(str(candidate)) not in used_targets:
                            break
                        dup_n += 1
            elif len(ordered_curves) == 1 and not multi_scan:
                candidate = base
            elif len(ordered_curves) == 1:
                candidate = base.with_name(f"{scan_stem}{base.suffix}")
                if os.path.normcase(str(candidate)) in used_targets:
                    dup_n = 2
                    while True:
                        candidate = base.with_name(f"{scan_stem}_{dup_n}{base.suffix}")
                        if os.path.normcase(str(candidate)) not in used_targets:
                            break
                        dup_n += 1
            else:
                tag = _safe_dat_stem(curve.label)
                candidate = base.with_name(f"{scan_stem}_{tag}{base.suffix}")
                if os.path.normcase(str(candidate)) in used_targets:
                    dup_n = idx + 1
                    while True:
                        candidate = base.with_name(f"{scan_stem}_{tag}_{dup_n}{base.suffix}")
                        if os.path.normcase(str(candidate)) not in used_targets:
                            break
                        dup_n += 1

            used_targets.add(os.path.normcase(str(candidate)))
            target = validate_output_path(candidate, sources)
            entries.append((target, pol_tag, curve))
        planned.append((gkey, scan_stem, entries))

    for gkey, scan_stem, entries in planned:
        scan_output_files: list[Path] = []
        component_entries: list[dict] = []

        for target, pol_tag, curve in entries:

            lam = float(curve.wavelength) if getattr(curve, "wavelength", None) else float(wavelength)
            angles = _curve_export_angle(curve, angle_mode, lam)
            ys = np.asarray(curve.y, dtype=float)
            errs = np.asarray(curve.y_err, dtype=float) if curve.y_err is not None else np.zeros_like(ys)
            res = getattr(curve, "resolution", None)
            res_arr = (
                np.asarray(res, dtype=float)
                if (include_resolution and res is not None and len(res) == len(ys))
                else None
            )
            write_res = bool(res_arr is not None and np.any(np.isfinite(res_arr)))

            lines: list[str] = []
            skipped_reasons: list[tuple[int, str]] = []
            curve_indices = getattr(curve, "indices", None)
            for i in range(len(ys)):
                orig_idx = int(curve_indices[i]) if (curve_indices is not None and i < len(curve_indices)) else i
                ang = float(angles[i])
                val = float(ys[i])
                err = float(errs[i])
                r_val = float(res_arr[i]) if write_res else 0.0
                if not (np.isfinite(ang) and np.isfinite(val) and np.isfinite(err)):
                    skipped_reasons.append((orig_idx, "non-finite output value"))
                    continue
                if write_res and not np.isfinite(r_val):
                    skipped_reasons.append((orig_idx, "non-finite resolution value"))
                    continue
                if exclude_negative and val < 0.0:
                    skipped_reasons.append((orig_idx, "negative intensity excluded from SFM export"))
                    continue
                if remove_zeros and val == 0.0:
                    skipped_reasons.append((orig_idx, "zero intensity removed at SFM export"))
                    continue
                ang_str = repr(round(ang, 10))
                if write_res:
                    lines.append(f"{ang_str} {repr(val)} {repr(err)} {repr(r_val)}\n")
                else:
                    lines.append(f"{ang_str} {repr(val)} {repr(err)}\n")

            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                if lines:
                    handle.writelines(lines)
                else:
                    handle.write("All points are either zeros or negatives.\n")
            written.append((target, len(lines)))
            scan_output_files.append(target)
            component_entries.append({
                "pol": pol_tag or "nr",
                "is_polarized": pol_tag is not None,
                "candidate_points": int(len(ys)),
                "exported_points": int(len(lines)),
                "skipped": skipped_reasons,
                "wrote_resolution": write_res,
                "wavelength": lam,
                "normalization": getattr(curve, "normalization", "raw"),
                "theta_offset_deg": float(getattr(curve, "theta_offset_deg", 0.0) or 0.0),
            })

        if scan_records is not None:
            scan_records.append({
                "scan_stem": scan_stem,
                "directory": base.parent,
                "source_path": gkey,
                "output_files": scan_output_files,
                "components": component_entries,
            })

    return written


def _format_skip_list(skipped: list[tuple[int, str]]) -> str:
    if not skipped:
        return "none"
    counts: dict[str, int] = {}
    for _idx, reason in skipped:
        counts[reason] = counts.get(reason, 0) + 1
    parts = [f"{reason}: {count}" for reason, count in sorted(counts.items())]
    sample = ", ".join(f"{idx} ({reason})" for idx, reason in skipped[:40])
    if len(skipped) > 40:
        sample += f", ... +{len(skipped) - 40} more"
    return "; ".join(parts) + f". Indices: {sample}"


def write_pysared_summary(
    summary_path,
    *,
    input_file: str,
    output_files: Sequence[Path | str],
    components: Sequence[dict],
    angle_mode: str = "Qz",
    wavelength: float = 5.21,
    scan=None,
    norm_mode: str | None = None,
    source_paths: Iterable[str] = (),
) -> Path:
    """Write a pySAred_EH-compatible ``*_SFM_Data_reduction_summary.txt`` file.

    Always validates ``summary_path`` via :func:`validate_output_path` before
    opening so no loaded source file can ever be overwritten.
    """
    sources = [p for p in source_paths if p]
    if input_file:
        sources.append(str(input_file))
    if scan is not None and hasattr(scan, "all_source_paths"):
        sources.extend(str(p) for p in scan.all_source_paths() if p)
    elif scan is not None and getattr(scan, "file_path", None):
        sources.append(str(scan.file_path))
    target = validate_output_path(summary_path, sources)

    pol_order = [c["pol"] for c in components if c.get("is_polarized")]
    if any(p in ("ud", "du") for p in pol_order) or len(pol_order) > 2:
        unpack_mode = "4-state PNR unpacking"
    elif len(pol_order) >= 2:
        unpack_mode = "2-state NSF unpacking"
    elif len(pol_order) == 1:
        unpack_mode = "2-state NSF unpacking"
    else:
        unpack_mode = "No unpacking / NR"

    reduced_summary = (
        scan.reduced_info.summary
        if (scan is not None and getattr(scan, "is_reduced", False) and scan.reduced_info is not None)
        else None
    )
    params = getattr(scan, "reduction_params", None) if scan is not None else None
    effective_norm = norm_mode or (components[0].get("normalization") if components else "raw") or "raw"
    wrote_res = any(bool(c.get("wrote_resolution")) for c in components)

    lines: list[str] = [
        "pySAred Data reduction Summary",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Input file: {(reduced_summary.input_file if (reduced_summary and reduced_summary.input_file) else str(input_file)).replace(chr(92), '/')}",
        "Reduction mode: Single File Mode reduction (pySAview)",
        "",
    ]

    lines.append("Nomad unpacking:")
    lines.append(f"  Mode: {unpack_mode}")
    lines.append("  User confirmed: True")
    order_str = ", ".join(pol_order) if pol_order else "uu"
    lines.append(f"  Component order: {order_str}")
    if scan is not None and getattr(scan, "detector_shape", None):
        n_frames = int(scan.detector_shape[0])
        lines.append(f"  Raw detector frames: {n_frames}")
    elif reduced_summary is not None and reduced_summary.raw_detector_frames is not None:
        lines.append(f"  Raw detector frames: {reduced_summary.raw_detector_frames}")
    if components:
        pts_desc = ", ".join(f"{c['pol']}={c['candidate_points']}" for c in components)
        lines.append(f"  Points per component: {pts_desc}")
    if scan is not None and "Monitor1" in getattr(scan, "variables", {}):
        lines.append("  Monitor source: Monitor1 (monitor)")
    elif reduced_summary is not None and reduced_summary.monitor_source:
        lines.append(f"  Monitor source: {reduced_summary.monitor_source}")
    lines.append("")

    lines.append("Output data files:")
    if output_files:
        for out in output_files:
            lines.append("  " + str(out).replace("\\", "/"))
    else:
        lines.append("  none")
    lines.append("")

    # Instrument & export values
    lam_val = float(wavelength)
    if reduced_summary is not None and reduced_summary.wavelength_resolution is not None:
        dlam = reduced_summary.wavelength_resolution
    elif params is not None:
        dlam = params.wavelength_resolution
    else:
        dlam = 0.004
    d1 = (
        reduced_summary.distance_s1_mm
        if (reduced_summary is not None and reduced_summary.distance_s1_mm is not None)
        else (params.distance_s1_mm if params is not None else 2300.0)
    )
    d2 = (
        reduced_summary.distance_s2_mm
        if (reduced_summary is not None and reduced_summary.distance_s2_mm is not None)
        else (params.distance_s2_mm if params is not None else 290.0)
    )
    th_off = (
        reduced_summary.theta_offset_deg
        if (reduced_summary is not None and reduced_summary.theta_offset_deg is not None)
        else (params.theta_offset_deg if params is not None else 0.0)
    )
    orig_sared = (
        bool(reduced_summary.original_sared_resolution)
        if (reduced_summary is not None and reduced_summary.original_sared_resolution is not None)
        else bool(params is not None and params.resolution_mode == "sared")
    )
    rem_zeros = (
        bool(reduced_summary.remove_zeros)
        if (reduced_summary is not None and reduced_summary.remove_zeros is not None)
        else bool(params is not None and params.remove_zeros)
    )

    lines.append("Instrument and export values:")
    lines.append(f"  Wavelength: {_format_number_compact(lam_val)}")
    lines.append(f"  Wavelength resolution: {_format_number_compact(dlam)}")
    lines.append(f"  Distance S1-sample: {_format_number_compact(d1)}")
    lines.append(f"  Distance S2-sample: {_format_number_compact(d2)}")
    if reduced_summary is not None and reduced_summary.distance_sample_detector_mm is not None:
        lines.append(
            f"  Distance sample-detector: {_format_number_compact(reduced_summary.distance_sample_detector_mm)}"
        )
    lines.append(f"  Full angular offset: {_format_number_compact(th_off)}")
    lines.append(f"  Export angle: {angle_mode}")
    lines.append(f"  Add resolution column: {bool(wrote_res)}")
    lines.append(f"  Original Sared resolution mode: {bool(orig_sared)}")
    lines.append(f"  Remove zero intensities: {bool(rem_zeros)}")
    lines.append("")

    lines.append("Corrections:")
    if reduced_summary is not None and reduced_summary.corrections:
        for k, v in reduced_summary.corrections.items():
            lines.append(f"  {k}: {v}")
    else:
        divided = effective_norm != "raw"
        lines.append(f"  Divide by monitor/time: {bool(divided)}")
        if divided:
            norm_label = "time" if effective_norm == "time" else "monitor"
            lines.append(f"  Normalization channel: {norm_label}")
        lines.append(f"  Background subtraction: {bool(params.subtract_background) if params is not None else False}")
        lines.append(
            f"  Background skip threshold: {_format_number_compact(params.bkg_skip_qz) if params is not None else '0'}"
        )
        lines.append(f"  Overillumination correction: {bool(params.overillumination) if params is not None else False}")
        lines.append("  Sample shape: Segment / Rectangle / Square")
        lines.append(
            f"  Sample length: {_format_number_compact(params.sample_length_mm) if params is not None else '50'}"
        )
        lines.append(
            f"  Sample curvature: {_format_number_compact(params.curvature_rad) if params is not None else '0'}"
        )
        lines.append("  Direct-beam normalization: False")
        lines.append("  Direct-beam attenuator correction: not applied")
        scale_str = (
            _format_number_compact(params.scale_factor)
            if (params is not None and params.use_scale_factor)
            else "not applied"
        )
        lines.append(f"  Scale factor: {scale_str}")
    lines.append("")

    lines.append("ROI settings:")
    if reduced_summary is not None and reduced_summary.roi_settings:
        for k, v in reduced_summary.roi_settings.items():
            lines.append(f"  {k}: {v}")
    elif scan is not None:
        roi = getattr(scan, "working_detector_roi", None) or getattr(scan, "detector_roi", None)
        if roi is not None:
            x0, x1, y0, y1 = roi
            lines.append(
                f"  Main ROI: y_top={int(round(y0))}, y_bottom={int(round(y1))}, "
                f"x_left={int(round(x0))}, x_right={int(round(x1))}"
            )
        if params is not None and params.subtract_background:
            if params.bkg_roi_bounds is not None:
                bx0, bx1, by0, by1 = params.bkg_roi_bounds
                lines.append(
                    f"  Background ROI: y_top={int(round(by0))}, y_bottom={int(round(by1))}, "
                    f"x_left={int(round(bx0))}, x_right={int(round(bx1))}"
                )
            elif params.bkg_x_bounds is not None:
                bx0, bx1 = params.bkg_x_bounds
                lines.append(f"  Background ROI: x_left={int(round(bx0))}, x_right={int(round(bx1))}")
    lines.append("")

    lines.append("Slit values:")
    if reduced_summary is not None and reduced_summary.slit_values:
        for k, v in reduced_summary.slit_values.items():
            lines.append(f"  {k}: {v}")
    elif scan is not None and getattr(scan, "variables", None):
        n_pts = len(next(iter(scan.variables.values())).data)
        s1_arr, s2_arr, _ = extract_slit_widths(scan, n_pts)
        lines.append("  " + _format_slit_series_summary("s1", s1_arr))
        lines.append("  " + _format_slit_series_summary("s2", s2_arr))
    else:
        lines.append("  s1: unavailable")
        lines.append("  s2: unavailable")
    lines.append("")

    lines.append("Skipped/exported points:")
    if components:
        for comp in components:
            skipped_list = list(comp.get("skipped", []))
            cand_pts = int(comp["candidate_points"])
            if params is not None and not (scan is not None and getattr(scan, "is_reduced", False)):
                extra_left = max(0, int(params.skip_left))
                extra_right = max(0, int(params.skip_right))
                if extra_left or extra_right:
                    cand_pts += extra_left + extra_right
                    for i in range(extra_left):
                        skipped_list.append((i, "left skip-points setting"))
                    for i in range(extra_right):
                        skipped_list.append((cand_pts - extra_right + i, "right skip-points setting"))
            lines.append(f"  Component {comp['pol']}:")
            lines.append(f"    Total candidate points: {cand_pts}")
            lines.append(f"    Exported points: {comp['exported_points']}")
            lines.append(f"    Skipped points: {_format_skip_list(skipped_list)}")
    else:
        lines.append("  none")

    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return target


def map_table(frame_indices: np.ndarray, values: np.ndarray, uncertainty: np.ndarray,
              coordinates: dict[str, np.ndarray], *, partner_indices: np.ndarray | None = None):
    """(columns, rows) for a frame × pixel map in long format.

    ``coordinates`` maps column names to arrays of shape (n_rows,) [per frame] or
    (n_rows, nx) [per cell]; they are written between the index and value columns.
    """
    n_rows, nx = values.shape
    columns = ["Frame"] + (["PartnerFrame"] if partner_indices is not None else []) + ["XPixel"]
    columns += list(coordinates) + ["Value", "StdUncertainty"]
    pixels = np.arange(nx)
    per_cell = {k: (np.broadcast_to(np.asarray(v, float)[:, None], (n_rows, nx)) if np.ndim(v) == 1
                    else np.asarray(v, float)) for k, v in coordinates.items()}

    def rows():
        for r in range(n_rows):
            frame = int(frame_indices[r])
            lead = (frame,) if partner_indices is None else (frame, int(partner_indices[r]))
            cols = [per_cell[k][r].tolist() for k in per_cell]
            for x, rest in zip(pixels.tolist(), zip(*cols, values[r].tolist(), uncertainty[r].tolist())):
                yield lead + (x,) + rest

    return columns, rows()
