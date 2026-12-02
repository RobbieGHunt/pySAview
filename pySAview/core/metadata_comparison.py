"""Pure multi-scan metadata & motor comparison builder (no UI dependencies)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pySAview.core.models import ScanData
from pySAview.core.reduction.overillumination import extract_slit_widths
from pySAview.core.reduction.polarization import detect_scan_polarization_mode
from pySAview.core.waterfall import waterfall_order

MISSING = "—"


@dataclass(frozen=True)
class ComparisonRow:
    """One parameter row across a sequence of compared scans."""

    category: str
    parameter: str
    values: tuple[str, ...]
    differs: bool


@dataclass(frozen=True)
class ComparisonTable:
    """Structured multi-scan metadata comparison table."""

    scan_headers: tuple[str, ...]
    scan_paths: tuple[str, ...]
    rows: tuple[ComparisonRow, ...]

    def to_tsv_parts(
        self,
        rows_subset: Sequence[ComparisonRow] | None = None,
    ) -> tuple[list[str], list[str], list[list[str]]]:
        """Build ``(header_lines, columns, rows)`` suitable for ``write_table`` or clipboard TSV."""
        selected = list(self.rows if rows_subset is None else rows_subset)
        header = [
            "pySAview multi-scan metadata & motor comparison.",
            f"Compared scans ({len(self.scan_headers)}): " + ", ".join(self.scan_headers),
        ]
        for hdr, path in zip(self.scan_headers, self.scan_paths):
            header.append(f"Scan {hdr}: {path}")
        columns = ["Category", "Parameter", "Differs", *self.scan_headers]
        data_rows = [
            [r.category, r.parameter, "Yes" if r.differs else "No", *r.values]
            for r in selected
        ]
        return header, columns, data_rows

    def to_tsv_text(self, rows_subset: Sequence[ComparisonRow] | None = None) -> str:
        """Render the comparison table as clipboard-ready tab-separated text."""
        _header, columns, data_rows = self.to_tsv_parts(rows_subset)
        lines = ["\t".join(columns)]
        for row in data_rows:
            lines.append("\t".join(" ".join(str(cell).split()) for cell in row))
        return "\n".join(lines) + "\n"


def _scan_column_headers(scans: Sequence[ScanData]) -> tuple[str, ...]:
    raw_labels: list[str] = []
    for idx, s in enumerate(scans):
        if s.metadata.run_number is not None:
            raw_labels.append(f"#{s.metadata.run_number}")
        elif s.display_name:
            raw_labels.append(s.display_name)
        elif s.file_path:
            raw_labels.append(Path(s.file_path).stem or Path(s.file_path).name)
        else:
            raw_labels.append(f"Scan {idx + 1}")

    # Disambiguate duplicate labels cleanly
    counts: dict[str, int] = {}
    for lbl in raw_labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    name_counts: dict[tuple[str, str], int] = {}
    for s, lbl in zip(scans, raw_labels):
        fname = Path(s.file_path).name if s.file_path else ""
        name_counts[(lbl, fname)] = name_counts.get((lbl, fname), 0) + 1
    used_headers: dict[str, int] = {}
    headers: list[str] = []
    for s, lbl in zip(scans, raw_labels):
        if counts[lbl] <= 1:
            cand = lbl
        else:
            p = Path(s.file_path) if s.file_path else None
            fname = p.name if p is not None else ""
            if fname and fname != lbl and name_counts[(lbl, fname)] == 1:
                cand = f"{lbl} ({fname})"
            elif p is not None and p.parent.name:
                cand = f"{lbl} ({p.parent.name}/{fname})" if fname else f"{lbl} ({p.parent.name})"
            else:
                cand = lbl
            if cand in used_headers:
                used_headers[cand] += 1
                cand = f"{cand} ({used_headers[cand]})"
            else:
                used_headers[cand] = 1
                if cand == lbl:
                    cand = f"{lbl} (1)"
        headers.append(cand)
    return tuple(headers)


def _fmt_num(val: float | int | None, digits: int = 5) -> str:
    if val is None:
        return MISSING
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(fv):
        return MISSING
    return f"{fv:.{digits}g}"


def _fmt_fixed(val: float | int | None, decimals: int = 1) -> str:
    if val is None:
        return MISSING
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(fv):
        return MISSING
    return f"{fv:.{decimals}f}"


def _fmt_range(arr: np.ndarray | None, written: np.ndarray | None = None, digits: int = 4) -> str:
    if arr is None or len(arr) == 0:
        return MISSING
    vals = np.asarray(arr, dtype=float).reshape(-1)
    if written is not None and len(written) > 0:
        n = min(vals.size, len(written))
        w = np.asarray(written[:n], dtype=bool)
        vals = vals[:n][w]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return MISSING
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if abs(hi - lo) <= 1e-9:
        return f"{lo:.{digits}g}"
    return f"{lo:.{digits}g} – {hi:.{digits}g}"


def _fmt_pol(scan: ScanData) -> str:
    mode = detect_scan_polarization_mode(scan)
    return {
        "4ch": "4-ch PNR (uu, ud, dd, du)",
        "2ch": "2-ch PNR (u, d)",
        "nr": "NR (unpolarized)",
    }[mode]


def _fmt_steps(scan: ScanData) -> str:
    if scan.is_reduced and scan.reduced_info is not None:
        counts = [len(ch.intensity) for ch in scan.reduced_info.channels.values()]
        if not counts:
            return MISSING
        return f"{max(counts)} pts ({len(counts)} ch)"
    n_steps = len(next(iter(scan.variables.values())).data) if scan.variables else 0
    if n_steps == 0:
        return MISSING
    wf = getattr(scan, "written_frames", None)
    if wf is not None and len(wf) >= n_steps:
        n_w = int(np.count_nonzero(np.asarray(wf, dtype=bool)[:n_steps]))
        return f"{n_w} / {n_steps}"
    return str(n_steps)


def _fmt_motor(scan: ScanData, name: str) -> str:
    m = scan.motors.get(name)
    if m is None:
        return MISSING
    return _fmt_num(m.value, digits=5)


def _fmt_slit(scan: ScanData, which: int) -> str:
    if scan.is_reduced:
        summary = scan.reduced_info.summary if scan.reduced_info else None
        if summary and summary.slit_values:
            key_candidates = ("s1h", "S1", "s1") if which == 0 else ("s2h", "S2", "s2")
            for k, v in summary.slit_values.items():
                if any(c.lower() in k.lower() for c in key_candidates):
                    return str(v).strip() or MISSING
        return MISSING
    n_pts = len(next(iter(scan.variables.values())).data) if scan.variables else 1
    s1, s2, _src = extract_slit_widths(scan, max(1, n_pts))
    arr = s1 if which == 0 else s2
    return _fmt_range(arr, getattr(scan, "written_frames", None), digits=4)


def _fmt_roi(scan: ScanData) -> str:
    roi = scan.working_detector_roi or scan.detector_roi
    if roi is None or len(roi) != 4:
        return MISSING
    x0, x1, y0, y1 = roi
    return f"X {x0:g}–{x1:g}, Y {y0:g}–{y1:g}"


def _make_row(category: str, parameter: str, values: Sequence[str]) -> ComparisonRow:
    vals = tuple(str(v) if (v is not None and str(v).strip() != "") else MISSING for v in values)
    differs = len(vals) >= 2 and len(set(vals)) > 1
    return ComparisonRow(category=category, parameter=parameter, values=vals, differs=differs)


def build_metadata_comparison(scans: Sequence[ScanData]) -> ComparisonTable:
    """Build a structured comparison table across ``scans`` ordered by scan number."""
    if not scans:
        return ComparisonTable(scan_headers=(), scan_paths=(), rows=())

    # Order deterministically by ascending scan number (then load order for unnumbered)
    path_to_indices: dict[str, list[int]] = {}
    keys: list[str] = []
    for idx, s in enumerate(scans):
        k = str(s.file_path) if s.file_path else f"__scan_{idx}__"
        keys.append(k)
        path_to_indices.setdefault(k, []).append(idx)
    ordered_keys = waterfall_order(list(dict.fromkeys(keys)))
    ordered_scans: list[ScanData] = []
    for k in ordered_keys:
        for idx in path_to_indices[k]:
            ordered_scans.append(scans[idx])

    headers = _scan_column_headers(ordered_scans)
    paths = tuple(str(s.file_path) for s in ordered_scans)
    rows: list[ComparisonRow] = []

    def add_if_any(category: str, parameter: str, vals: Sequence[str], *, always: bool = False) -> None:
        cleaned = [str(v).strip() if (v is not None and str(v).strip() != "") else MISSING for v in vals]
        if always or any(v != MISSING for v in cleaned):
            rows.append(_make_row(category, parameter, cleaned))

    # 1. Experiment & Polarization
    add_if_any(
        "Experiment",
        "Run Number",
        [f"#{s.metadata.run_number}" if s.metadata.run_number is not None else MISSING for s in ordered_scans],
        always=True,
    )
    add_if_any(
        "Experiment",
        "Source Type",
        [
            f"pySAred ({s.reduced_info.mode})" if (s.is_reduced and s.reduced_info) else "Raw NeXus (.nxs)"
            for s in ordered_scans
        ],
        always=True,
    )
    add_if_any("Experiment", "Polarization", [_fmt_pol(s) for s in ordered_scans], always=True)
    add_if_any("Experiment", "Title", [s.metadata.title or MISSING for s in ordered_scans], always=True)
    add_if_any("Experiment", "Subtitle", [s.metadata.subtitle or MISSING for s in ordered_scans])
    add_if_any("Experiment", "Start Time", [s.metadata.start_time or MISSING for s in ordered_scans])
    add_if_any(
        "Experiment",
        "Duration (s)",
        [_fmt_fixed(s.metadata.duration, 1) for s in ordered_scans],
    )
    add_if_any(
        "Experiment",
        "Mode / Preset",
        [
            (
                f"{s.metadata.mode} ({_fmt_num(s.metadata.preset, digits=6)})"
                if (s.metadata.mode and _fmt_num(s.metadata.preset, digits=6) != MISSING)
                else (s.metadata.mode or MISSING)
            )
            for s in ordered_scans
        ],
    )
    add_if_any("Experiment", "Steps (written)", [_fmt_steps(s) for s in ordered_scans], always=True)
    add_if_any(
        "Experiment",
        "Reactor Power (kW)",
        [_fmt_fixed(s.metadata.reactor_power, 2) for s in ordered_scans],
    )
    add_if_any("Experiment", "Sample ID", [s.metadata.sample_id or MISSING for s in ordered_scans])
    add_if_any("Experiment", "Chemical Formula", [s.metadata.chemical_formula or MISSING for s in ordered_scans])
    add_if_any("Experiment", "Sample Size", [s.metadata.sample_size or MISSING for s in ordered_scans])

    # 2. Environment Sensors (union across all scans)
    all_env_keys: list[str] = sorted({
        k
        for s in ordered_scans
        for k in (s.metadata.environment_variables or {}).keys()
    })
    leaf_counts: dict[str, int] = {}
    for k in all_env_keys:
        leaf = k.split("/")[-1]
        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1
    for env_key in all_env_keys:
        leaf = env_key.split("/")[-1]
        label = leaf if leaf_counts[leaf] == 1 else env_key
        vals = [
            _fmt_num((s.metadata.environment_variables or {}).get(env_key), digits=4)
            for s in ordered_scans
        ]
        add_if_any("Environment", label, vals)

    # 3. Key Optics, Angles & Slits
    add_if_any(
        "Optics & Slits",
        "th range (°)",
        [
            _fmt_range(s.variables["th"].data if "th" in s.variables else None, getattr(s, "written_frames", None))
            for s in ordered_scans
        ],
    )
    add_if_any(
        "Optics & Slits",
        "tth range (°)",
        [
            _fmt_range(s.variables["tth"].data if "tth" in s.variables else None, getattr(s, "written_frames", None))
            for s in ordered_scans
        ],
    )
    add_if_any("Optics & Slits", "s1h (mm)", [_fmt_slit(s, 0) for s in ordered_scans])
    add_if_any("Optics & Slits", "s2h (mm)", [_fmt_slit(s, 1) for s in ordered_scans])
    featured_motors = ("pol_tr", "ana_tr")
    for fm in featured_motors:
        unit = next((s.motors[fm].units for s in ordered_scans if fm in s.motors and s.motors[fm].units), "mm")
        add_if_any("Optics & Slits", f"{fm} ({unit})", [_fmt_motor(s, fm) for s in ordered_scans])
    add_if_any(
        "Optics & Slits",
        "Wavelength (Å)",
        [
            _fmt_num(s.reduced_info.wavelength, digits=5)
            if (s.is_reduced and s.reduced_info and s.reduced_info.wavelength is not None)
            else MISSING
            for s in ordered_scans
        ],
    )
    add_if_any("Optics & Slits", "Signal ROI (px)", [_fmt_roi(s) for s in ordered_scans])

    # 4. Remaining Motors (sorted alphabetically)
    all_motors = sorted({
        m_name
        for s in ordered_scans
        for m_name in (s.motors or {}).keys()
        if m_name not in featured_motors
    })
    for m_name in all_motors:
        unit = next((s.motors[m_name].units for s in ordered_scans if m_name in s.motors and s.motors[m_name].units), "")
        param_label = f"{m_name} ({unit})" if unit else m_name
        add_if_any("Motors", param_label, [_fmt_motor(s, m_name) for s in ordered_scans])

    return ComparisonTable(
        scan_headers=headers,
        scan_paths=paths,
        rows=tuple(rows),
    )


__all__ = [
    "ComparisonRow",
    "ComparisonTable",
    "MISSING",
    "build_metadata_comparison",
]
