"""Read-only loader for pySAred / pySAred_EH reduced reflectivity ``.dat`` and summary ``.txt`` files.

Supports:
- Single File Mode (SFM) outputs: ``{base}_{pol} ({db}) SFM.dat``
- Batch / MFM outputs: ``{base}_psd_{pol} ({db}).dat`` and ``{base}_psd ({db}).dat``
- Companion summary files: ``{base}_SFM_Data_reduction_summary.txt`` and
  ``{base}_Data_reduction_summary.txt``
- Generic 3- or 4-column space-delimited reflectivity ``.dat`` files
  (``angle  I  dI  [Resolution_sigma]``)
- 1-channel unpolarized (NR), 2-channel polarized (``uu``, ``dd``), and
  4-channel analyzer PNR (``uu``, ``ud``, ``dd``, ``du``) datasets.

All files are opened strictly read-only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np

from pySAview.core.models import (
    PySAredSummary,
    ReducedChannelData,
    ReducedScanInfo,
    ScanData,
    ScanMetadata,
    ScanVariable,
)
from pySAview.core.reduction.polarization import (
    CANONICAL_POLARIZATION_ORDER,
    canonical_pol_tag,
)

DEFAULT_REDUCED_WAVELENGTH: float = 5.21
NEXUS_EXTENSIONS: frozenset[str] = frozenset({".nxs", ".nexus", ".h5", ".hdf5", ".hdf"})

_SFM_POL_RE = re.compile(
    r"^(?P<base>.+?)_(?P<pol>uu|dd|ud|du)\s*\((?P<db>[^)]*)\)\s*SFM\.dat$",
    re.IGNORECASE,
)
_SFM_PLAIN_RE = re.compile(
    r"^(?P<base>.+?)\s*\((?P<db>[^)]*)\)\s*SFM\.dat$",
    re.IGNORECASE,
)
_BATCH_POL_RE = re.compile(
    r"^(?P<base>.+?)_psd_(?P<pol>uu|dd|ud|du)\s*\((?P<db>[^)]*)\)\.dat$",
    re.IGNORECASE,
)
_BATCH_NR_RE = re.compile(
    r"^(?P<base>.+?)_psd\s*\((?P<db>[^)]*)\)\.dat$",
    re.IGNORECASE,
)
_SIMPLE_POL_RE = re.compile(
    r"^(?P<base>.+?)_(?P<pol>uu|dd|ud|du|u_off|d_on|u|d)\.dat$",
    re.IGNORECASE,
)
_SUMMARY_SFM_RE = re.compile(
    r"^(?P<base>.+?)_SFM_Data_reduction_summary\.txt$",
    re.IGNORECASE,
)
_SUMMARY_BATCH_RE = re.compile(
    r"^(?P<base>.+?)_Data_reduction_summary\.txt$",
    re.IGNORECASE,
)
_NON_REFLECTIVITY_DAT_RE = re.compile(
    r"(?:_monitors_time\.dat$|2dmap|points_\(qx)",
    re.IGNORECASE,
)
_RUN_NUMBER_RE = re.compile(r"^(?P<num>\d{2,})(?:[^0-9]|$)")


@dataclass(frozen=True)
class ParsedDatFilename:
    """Structured metadata extracted from a pySAred ``.dat`` filename."""

    base_name: str
    channel: str | None
    db_tag: str
    mode: str  # "SFM", "Batch", or "dat"


@dataclass
class ReducedLoadGroup:
    """One logical reduced pySAred scan to load (possibly spanning 1-4 ``.dat`` files)."""

    dat_paths: list[Path] = field(default_factory=list)
    summary_path: Path | None = None
    group_key: tuple[str, str, str, str] | None = None
    opened_via_summary: bool = False


def _basename_any_os(raw_path: str) -> str:
    parts = [p for p in re.split(r"[/\\]+", str(raw_path).strip()) if p]
    return parts[-1] if parts else ""


def _parse_optional_float(value: str) -> float | None:
    text = str(value).strip()
    if not text or text.lower() in {"none", "not applied", "unavailable", "n/a"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if np.isfinite(val) else None


def _parse_optional_int(value: str) -> int | None:
    text = str(value).strip()
    if not text or text.lower() in {"none", "not found", "unavailable", "n/a"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_optional_bool(value: str) -> bool | None:
    low = str(value).strip().lower()
    if low in {"true", "yes", "1"}:
        return True
    if low in {"false", "no", "0"}:
        return False
    return None


def _extract_run_number(text: str) -> int | None:
    stem = _basename_any_os(text)
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    match = _RUN_NUMBER_RE.match(stem.strip())
    if match:
        try:
            return int(match.group("num"))
        except ValueError:
            return None
    return None


def is_nexus_path(path: Path | str) -> bool:
    """True when ``path`` has a NeXus / HDF5 extension (excluding ``.pysaview.h5`` sessions)."""
    from pySAview.core.source_safety import is_session_extension

    p = Path(path)
    if is_session_extension(p):
        return False
    return p.suffix.lower() in NEXUS_EXTENSIONS


def is_non_reflectivity_dat(path: Path | str) -> bool:
    """True for pySAred auxiliary ``.dat`` exports (2D maps, Qx/Qz clouds, monitors/time)."""
    return bool(_NON_REFLECTIVITY_DAT_RE.search(Path(path).name))


def is_pysared_dat_path(path: Path | str) -> bool:
    """True when ``path`` is a candidate pySAred 1D reflectivity ``.dat`` file."""
    p = Path(path)
    return p.suffix.lower() == ".dat" and not is_non_reflectivity_dat(p)


def is_pysared_summary_path(path: Path | str) -> bool:
    """True when ``path`` is a pySAred_EH data-reduction summary ``.txt`` file."""
    p = Path(path)
    if p.suffix.lower() != ".txt":
        return False
    name = p.name
    if _SUMMARY_SFM_RE.match(name) or _SUMMARY_BATCH_RE.match(name):
        return True
    if p.is_file():
        try:
            with open(p, "r", encoding="utf-8-sig", errors="replace") as handle:
                for _ in range(5):
                    line = handle.readline()
                    if not line:
                        break
                    stripped = line.strip()
                    if stripped:
                        return stripped.lower().startswith("pysared data reduction summary")
        except OSError:
            return False
    return False


def is_supported_scan_path(path: Path | str) -> bool:
    """True for NeXus files, pySAred reflectivity ``.dat`` files, and summary ``.txt`` files."""
    return is_nexus_path(path) or is_pysared_dat_path(path) or is_pysared_summary_path(path)


def parse_pysared_dat_filename(path: Path | str) -> ParsedDatFilename:
    """Extract scan base name, polarization channel, DB tag, and reduction mode from a ``.dat`` filename."""
    p = Path(path)
    name = p.name
    if is_non_reflectivity_dat(p):
        raise ValueError(
            f"'{name}' is a pySAred auxiliary/2D export, not a 1D reduced reflectivity .dat file."
        )

    for regex, mode in (
        (_SFM_POL_RE, "SFM"),
        (_BATCH_POL_RE, "Batch"),
    ):
        match = regex.match(name)
        if match:
            return ParsedDatFilename(
                base_name=match.group("base").strip(),
                channel=canonical_pol_tag(match.group("pol")),
                db_tag=match.group("db").strip(),
                mode=mode,
            )

    match = _SFM_PLAIN_RE.match(name)
    if match:
        return ParsedDatFilename(
            base_name=match.group("base").strip(),
            channel=None,
            db_tag=match.group("db").strip(),
            mode="SFM",
        )

    match = _BATCH_NR_RE.match(name)
    if match:
        return ParsedDatFilename(
            base_name=match.group("base").strip(),
            channel=None,
            db_tag=match.group("db").strip(),
            mode="Batch",
        )

    match = _SIMPLE_POL_RE.match(name)
    if match:
        pol_raw = match.group("pol").lower()
        if pol_raw == "u_off":
            pol_tag = "uu"
        elif pol_raw == "d_on":
            pol_tag = "dd"
        else:
            pol_tag = canonical_pol_tag(pol_raw)
        return ParsedDatFilename(
            base_name=match.group("base").strip(),
            channel=pol_tag,
            db_tag="",
            mode="dat",
        )

    return ParsedDatFilename(
        base_name=p.stem,
        channel=None,
        db_tag="",
        mode="dat",
    )


def parse_pysared_summary(path: Path | str) -> PySAredSummary:
    """Parse a pySAred_EH / pySAview ``*_Data_reduction_summary.txt`` file (read-only)."""
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Summary file not found: {target}")

    raw_text = target.read_text(encoding="utf-8-sig", errors="replace")
    lines = raw_text.splitlines()
    first_nonempty = next((ln.strip() for ln in lines if ln.strip()), "")
    if not first_nonempty.lower().startswith("pysared data reduction summary"):
        raise ValueError(
            f"'{target.name}' is not a pySAred Data reduction Summary file."
        )

    summary = PySAredSummary(summary_path=str(target), raw_text=raw_text)
    section = ""
    current_comp: str | None = None

    for raw_line in lines[1:]:
        if not raw_line.strip():
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" \t"))
        stripped = raw_line.strip()

        if indent == 0:
            current_comp = None
            if stripped.endswith(":"):
                section = stripped[:-1].strip().lower()
                continue
            if ":" in stripped:
                key, val = stripped.split(":", 1)
                key_l = key.strip().lower()
                val_s = val.strip()
                if key_l == "generated":
                    summary.generated = val_s
                elif key_l == "input file":
                    summary.input_file = val_s
                elif key_l == "reduction mode":
                    summary.reduction_mode = val_s
                elif key_l == "nomad unpacking":
                    summary.unpack_mode = val_s
                    section = ""
                continue

        if section == "output data files":
            if stripped.lower() != "none":
                summary.output_files.append(stripped)
            continue

        if section == "skipped/exported points":
            comp_match = re.match(r"^Component\s+([^:]+):$", stripped, re.IGNORECASE)
            if comp_match:
                comp_key = comp_match.group(1).strip().lower()
                current_comp = comp_key
                summary.component_stats.setdefault(comp_key, {})
                continue
            if current_comp is not None and ":" in stripped:
                k, v = stripped.split(":", 1)
                summary.component_stats[current_comp][k.strip()] = v.strip()
            continue

        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key_s = key.strip()
        key_l = key_s.lower()
        val_s = val.strip()

        if section == "nomad unpacking":
            if key_l == "mode":
                summary.unpack_mode = val_s
            elif key_l == "user confirmed":
                summary.user_confirmed = _parse_optional_bool(val_s)
            elif key_l == "component order":
                summary.component_order = [
                    canonical_pol_tag(tok) or tok.strip().lower()
                    for tok in val_s.split(",")
                    if tok.strip()
                ]
            elif key_l == "raw detector frames":
                summary.raw_detector_frames = _parse_optional_int(val_s)
            elif key_l == "nomad total_steps":
                summary.nomad_total_steps = _parse_optional_int(val_s)
            elif key_l == "detected components":
                summary.detected_components = _parse_optional_int(val_s)
            elif key_l == "detection reason":
                summary.detection_reason = val_s
            elif key_l == "points per component":
                for part in val_s.split(","):
                    if "=" in part:
                        ck, cv = part.split("=", 1)
                        parsed_n = _parse_optional_int(cv)
                        if parsed_n is not None:
                            summary.points_per_component[ck.strip().lower()] = parsed_n
            elif key_l == "monitor source":
                summary.monitor_source = val_s
        elif section == "instrument and export values":
            if key_l == "wavelength":
                summary.wavelength = _parse_optional_float(val_s)
            elif key_l == "wavelength resolution":
                summary.wavelength_resolution = _parse_optional_float(val_s)
            elif key_l == "distance s1-sample":
                summary.distance_s1_mm = _parse_optional_float(val_s)
            elif key_l == "distance s2-sample":
                summary.distance_s2_mm = _parse_optional_float(val_s)
            elif key_l == "distance sample-detector":
                summary.distance_sample_detector_mm = _parse_optional_float(val_s)
            elif key_l == "full angular offset":
                summary.theta_offset_deg = _parse_optional_float(val_s)
            elif key_l == "export angle":
                norm_ang = {"qz": "Qz", "degrees": "Degrees", "radians": "Radians"}.get(val_s.lower())
                if norm_ang is not None:
                    summary.export_angle = norm_ang
            elif key_l == "add resolution column":
                summary.add_resolution_column = _parse_optional_bool(val_s)
            elif key_l == "original sared resolution mode":
                summary.original_sared_resolution = _parse_optional_bool(val_s)
            elif key_l == "remove zero intensities":
                summary.remove_zeros = _parse_optional_bool(val_s)
        elif section == "corrections":
            summary.corrections[key_s] = val_s
        elif section == "roi settings":
            summary.roi_settings[key_s] = val_s
        elif section == "slit values":
            summary.slit_values[key_s] = val_s

    return summary


def find_companion_summary(
    dat_path: Path | str,
    parsed: ParsedDatFilename | None = None,
) -> Path | None:
    """Locate a companion ``*_Data_reduction_summary.txt`` in the same folder as ``dat_path``."""
    target = Path(dat_path).resolve()
    folder = target.parent
    info = parsed if parsed is not None else parse_pysared_dat_filename(target)

    target_name_low = target.name.lower()
    candidates: list[Path] = []
    if info.mode == "SFM":
        candidates.append(folder / f"{info.base_name}_SFM_Data_reduction_summary.txt")
        candidates.append(folder / f"{info.base_name}_Data_reduction_summary.txt")
    else:
        candidates.append(folder / f"{info.base_name}_Data_reduction_summary.txt")
        candidates.append(folder / f"{info.base_name}_SFM_Data_reduction_summary.txt")

    for cand in candidates:
        if cand.is_file() and is_pysared_summary_path(cand):
            try:
                summary = parse_pysared_summary(cand)
            except Exception:
                continue
            if not summary.output_files or any(
                _basename_any_os(out).lower() == target_name_low for out in summary.output_files
            ):
                return cand.resolve()

    # Fallback: scan summary files in the same folder referencing this filename
    try:
        for txt_path in sorted(folder.glob("*Data_reduction_summary.txt")):
            if not txt_path.is_file():
                continue
            try:
                summary = parse_pysared_summary(txt_path)
            except Exception:
                continue
            if any(_basename_any_os(out).lower() == target_name_low for out in summary.output_files):
                return txt_path.resolve()
    except OSError:
        pass
    return None


def resolve_summary_dat_files(
    summary: PySAredSummary,
    summary_dir: Path | str | None = None,
    *,
    local_only: bool = False,
) -> list[Path]:
    """Resolve the ``.dat`` files referenced by ``summary``, preferring files next to the summary.

    Pass 1 checks only ``summary_dir`` so a local copy of a summary never mixes
    local ``.dat`` files with stale files from an original absolute path.
    Pass 2 falls back to recorded absolute paths only when no local files exist
    and ``local_only`` is False.
    """
    folder = Path(summary_dir).resolve() if summary_dir is not None else Path(summary.summary_path).resolve().parent
    resolved: list[Path] = []
    seen: set[Path] = set()

    # Pass 1: check files residing next to the summary in ``folder``.
    for raw_entry in summary.output_files:
        base_name = _basename_any_os(raw_entry)
        candidates: list[Path] = []
        if base_name:
            candidates.append(folder / base_name)
        direct = Path(raw_entry)
        if not direct.is_absolute():
            candidates.append(folder / direct)

        for cand in candidates:
            try:
                if cand.is_file() and is_pysared_dat_path(cand):
                    c_res = cand.resolve()
                    if c_res not in seen:
                        seen.add(c_res)
                        resolved.append(c_res)
                    break
            except OSError:
                continue

    if resolved:
        return resolved

    # Pass 2: if no local files exist, fall back to absolute paths recorded in the summary
    # (disabled for directory-scoped import refreshes).
    if not local_only:
        for raw_entry in summary.output_files:
            direct = Path(raw_entry)
            if not direct.is_absolute():
                continue
            try:
                if direct.is_file() and is_pysared_dat_path(direct):
                    c_res = direct.resolve()
                    if c_res not in seen:
                        seen.add(c_res)
                        resolved.append(c_res)
            except OSError:
                continue

        if resolved:
            return resolved

    # Pass 3: fallback if summary omitted Output data files or files were renamed keeping base name
    summary_name = Path(summary.summary_path).name
    m_sfm = _SUMMARY_SFM_RE.match(summary_name)
    m_batch = _SUMMARY_BATCH_RE.match(summary_name)
    base = m_sfm.group("base") if m_sfm else (m_batch.group("base") if m_batch else "")
    if base:
        for dat in sorted(folder.glob("*.dat")):
            if not is_pysared_dat_path(dat):
                continue
            try:
                parsed = parse_pysared_dat_filename(dat)
            except ValueError:
                continue
            if parsed.base_name.lower() == base.lower():
                c_res = dat.resolve()
                if c_res not in seen:
                    seen.add(c_res)
                    resolved.append(c_res)
    return resolved


def _convert_angles(
    angle: np.ndarray,
    angle_mode: str,
    wavelength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(qz, theta_deg)`` while keeping the native coordinate exact."""
    arr = np.asarray(angle, dtype=float)
    lam = float(wavelength)
    if angle_mode == "Qz":
        qz = arr.copy()
        arg = qz * lam / (4.0 * np.pi)
        valid_sin = np.isfinite(arg) & (np.abs(arg) <= 1.0)
        theta_deg = np.full_like(qz, np.nan)
        theta_deg[valid_sin] = np.degrees(np.arcsin(arg[valid_sin]))
        return qz, theta_deg
    if angle_mode == "Degrees":
        theta_deg = arr.copy()
        qz = (4.0 * np.pi / lam) * np.sin(np.radians(theta_deg))
        return qz, theta_deg
    if angle_mode == "Radians":
        theta_deg = np.degrees(arr)
        qz = (4.0 * np.pi / lam) * np.sin(arr)
        return qz, theta_deg
    raise ValueError(f"Unsupported pySAred export angle mode: {angle_mode!r}")


def read_pysared_dat(
    path: Path | str,
    *,
    angle_mode: str = "Qz",
    wavelength: float = DEFAULT_REDUCED_WAVELENGTH,
    channel: str | None = None,
) -> ReducedChannelData:
    """Read a single pySAred 3- or 4-column reduced reflectivity ``.dat`` file (read-only)."""
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Reduced data file not found: {target}")
    if is_non_reflectivity_dat(target):
        raise ValueError(
            f"'{target.name}' is not a 1D reduced reflectivity .dat file."
        )
    if angle_mode not in ("Qz", "Degrees", "Radians"):
        raise ValueError(f"Unsupported angle mode: {angle_mode!r}")
    if not np.isfinite(wavelength) or float(wavelength) <= 0.0:
        raise ValueError("Wavelength must be a positive finite number.")

    raw_text = target.read_text(encoding="utf-8-sig", errors="replace")
    rows: list[list[float]] = []
    expected_cols: int | None = None

    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        low = stripped.lower()
        if low.startswith("all points are either zeros or negatives"):
            raise ValueError(
                f"'{target.name}' contains no valid points ('{stripped}')."
            )
        if low.startswith("alpha_i limits:") or low.startswith("index\t"):
            raise ValueError(
                f"'{target.name}' appears to be a pySAred 2D map or monitor table, not 1D reflectivity."
            )
        parts = stripped.split()
        if len(parts) not in (3, 4):
            raise ValueError(
                f"'{target.name}' line {lineno}: expected 3 or 4 numeric columns "
                f"(angle, I, dI[, Resolution]), found {len(parts)}."
            )
        if expected_cols is None:
            expected_cols = len(parts)
        elif len(parts) != expected_cols:
            raise ValueError(
                f"'{target.name}' line {lineno}: inconsistent column count "
                f"(expected {expected_cols}, found {len(parts)})."
            )
        try:
            vals = [float(tok) for tok in parts]
        except ValueError as exc:
            raise ValueError(
                f"'{target.name}' line {lineno}: non-numeric value in reduced reflectivity data."
            ) from exc
        rows.append(vals)

    if not rows:
        raise ValueError(f"'{target.name}' contains no numeric reflectivity rows.")

    table = np.asarray(rows, dtype=float)
    angle = table[:, 0]
    intensity = table[:, 1]
    uncertainty = table[:, 2]
    resolution = table[:, 3] if table.shape[1] == 4 else None

    if not (np.all(np.isfinite(angle)) and np.all(np.isfinite(intensity)) and np.all(np.isfinite(uncertainty))):
        raise ValueError(f"'{target.name}' contains non-finite values in angle, intensity, or uncertainty.")
    if np.any(uncertainty < 0.0):
        raise ValueError(f"'{target.name}' contains negative uncertainty values.")
    if resolution is not None and not np.all(np.isfinite(resolution)):
        raise ValueError(f"'{target.name}' contains non-finite resolution values.")

    if channel is None:
        channel = parse_pysared_dat_filename(target).channel

    qz, theta_deg = _convert_angles(angle, angle_mode, wavelength)
    return ReducedChannelData(
        channel=canonical_pol_tag(channel) if channel is not None else None,
        source_path=str(target),
        angle=angle,
        intensity=intensity,
        uncertainty=uncertainty,
        resolution=resolution,
        angle_mode=angle_mode,
        qz=qz,
        theta_deg=theta_deg,
    )


def _group_key_for_dat(path: Path, parsed: ParsedDatFilename) -> tuple[str, str, str, str]:
    return (
        str(path.resolve().parent).lower(),
        parsed.base_name.lower(),
        parsed.db_tag.lower(),
        parsed.mode.lower(),
    )


def group_input_paths(
    paths: Sequence[Path | str],
    *,
    local_summary_only: bool = False,
) -> list[tuple[str, Any]]:
    """Classify and group input paths into NeXus single-file specs and grouped pySAred specs.

    - Multiple ``.dat`` files belonging to the same reduced scan (same folder,
      base name, DB tag, and mode, with distinct polarization channels) are
      merged into one :class:`ReducedLoadGroup`.
    - Summary ``.txt`` files expand to their companion ``.dat`` files in the
      same folder and coalesce with any explicitly selected ``.dat`` files from
      the same scan.
    - Non-NeXus / unrecognized files are preserved as single items so callers
      report a clear error per invalid path.
    """
    ordered_specs: list[tuple[str, Any]] = []
    reduced_by_group: dict[tuple[str, str, str, str], ReducedLoadGroup] = {}
    reduced_by_summary: dict[Path, ReducedLoadGroup] = {}

    deduped = list(dict.fromkeys(Path(p).resolve() for p in paths))

    def _register_group(group: ReducedLoadGroup) -> None:
        ordered_specs.append(("reduced", group))
        if group.group_key is not None:
            reduced_by_group[group.group_key] = group
        if group.summary_path is not None:
            reduced_by_summary[group.summary_path] = group

    for target in deduped:
        if is_nexus_path(target):
            ordered_specs.append(("nexus", target))
            continue

        if is_pysared_summary_path(target):
            if target in reduced_by_summary:
                group = reduced_by_summary[target]
                group.opened_via_summary = True
                try:
                    summary = parse_pysared_summary(target)
                    for dat in resolve_summary_dat_files(summary, target.parent, local_only=local_summary_only):
                        if dat not in group.dat_paths:
                            group.dat_paths.append(dat)
                except Exception:
                    pass
                continue

            try:
                summary = parse_pysared_summary(target)
                dats = resolve_summary_dat_files(summary, target.parent, local_only=local_summary_only)
            except Exception:
                # Let the loader raise a clean per-file error with full context
                ordered_specs.append(
                    ("reduced", ReducedLoadGroup(dat_paths=[], summary_path=target, opened_via_summary=True))
                )
                continue

            gkey = None
            if dats:
                try:
                    gkey = _group_key_for_dat(dats[0], parse_pysared_dat_filename(dats[0]))
                except ValueError:
                    gkey = None

            if gkey is not None and gkey in reduced_by_group:
                group = reduced_by_group[gkey]
                group.summary_path = target
                group.opened_via_summary = True
                reduced_by_summary[target] = group
                for dat in dats:
                    if dat not in group.dat_paths:
                        group.dat_paths.append(dat)
            else:
                group = ReducedLoadGroup(
                    dat_paths=list(dats),
                    summary_path=target,
                    group_key=gkey,
                    opened_via_summary=True,
                )
                _register_group(group)
            continue

        if target.suffix.lower() == ".dat":
            if is_non_reflectivity_dat(target):
                ordered_specs.append(("reduced", ReducedLoadGroup(dat_paths=[target])))
                continue
            parsed = parse_pysared_dat_filename(target)
            gkey = _group_key_for_dat(target, parsed)
            companion = find_companion_summary(target, parsed)

            existing: ReducedLoadGroup | None = None
            if companion is not None and companion in reduced_by_summary:
                existing = reduced_by_summary[companion]
            elif gkey in reduced_by_group:
                cand_group = reduced_by_group[gkey]
                # Only merge distinct channels of the same scan
                existing_channels = set()
                for dp in cand_group.dat_paths:
                    try:
                        existing_channels.add(parse_pysared_dat_filename(dp).channel)
                    except ValueError:
                        pass
                if parsed.channel is not None and parsed.channel not in existing_channels:
                    existing = cand_group

            if existing is not None:
                if target not in existing.dat_paths:
                    existing.dat_paths.append(target)
                if existing.summary_path is None and companion is not None:
                    existing.summary_path = companion
                    reduced_by_summary[companion] = existing
                if existing.group_key is None:
                    existing.group_key = gkey
                    reduced_by_group[gkey] = existing
            else:
                group = ReducedLoadGroup(
                    dat_paths=[target],
                    summary_path=companion,
                    group_key=gkey,
                    opened_via_summary=False,
                )
                _register_group(group)
            continue

        # Fall back to NeXus path so unknown extensions surface a clear error
        ordered_specs.append(("nexus", target))

    return ordered_specs


def _channel_sort_order(
    keys: Sequence[str],
    summary: PySAredSummary | None,
) -> list[str]:
    order: list[str] = []
    if summary is not None and summary.component_order:
        for ch in summary.component_order:
            tag = canonical_pol_tag(ch) or ch
            if tag in keys and tag not in order:
                order.append(tag)
    for ch in CANONICAL_POLARIZATION_ORDER:
        if ch in keys and ch not in order:
            order.append(ch)
    for k in keys:
        if k not in order:
            order.append(k)
    return order


def _build_scan_from_reduced_info(
    info: ReducedScanInfo,
    *,
    file_path: str,
) -> ScanData:
    """Construct a complete ``ScanData`` from a populated :class:`ReducedScanInfo`."""
    ordered_keys = _channel_sort_order(list(info.channels.keys()), info.summary)
    ordered_channels = {k: info.channels[k] for k in ordered_keys}
    info.channels = ordered_channels

    ch_list = list(ordered_channels.values())
    qz_all = np.concatenate([c.qz for c in ch_list]) if ch_list else np.zeros(0, dtype=float)
    th_all = np.concatenate([c.theta_deg for c in ch_list]) if ch_list else np.zeros(0, dtype=float)
    i_all = np.concatenate([c.intensity for c in ch_list]) if ch_list else np.zeros(0, dtype=float)
    di_all = np.concatenate([c.uncertainty for c in ch_list]) if ch_list else np.zeros(0, dtype=float)
    var_all = di_all ** 2

    variables: dict[str, ScanVariable] = {
        "Qz": ScanVariable(
            index=0,
            name="Qz",
            label="Qz (Momentum Transfer)",
            unit="Å⁻¹",
            property="Reduced Coordinate",
            axis=1,
            is_scanned=True,
            data=qz_all,
            unit_source=info.angle_mode_source,
        ),
        "th": ScanVariable(
            index=1,
            name="th",
            label="Incident Angle",
            unit="deg",
            property="Reduced Coordinate",
            axis=1,
            is_scanned=True,
            data=th_all,
            unit_source=info.angle_mode_source,
        ),
        "Reflectivity": ScanVariable(
            index=2,
            name="Reflectivity",
            label="Reduced Reflectivity",
            unit="",
            property="pySAred Reduced",
            axis=0,
            is_scanned=False,
            data=i_all,
            variance=var_all,
            unit_source="pySAred reduced",
        ),
    }

    has_res = any(c.resolution is not None for c in ch_list)
    if has_res:
        res_chunks = [
            c.resolution if c.resolution is not None else np.full(len(c.intensity), np.nan, dtype=float)
            for c in ch_list
        ]
        res_unit = {"Qz": "Å⁻¹", "Degrees": "deg", "Radians": "rad"}.get(info.angle_mode, "")
        variables["Resolution"] = ScanVariable(
            index=len(variables),
            name="Resolution",
            label="Resolution σ",
            unit=res_unit,
            property="pySAred Resolution",
            axis=0,
            is_scanned=False,
            data=np.concatenate(res_chunks),
            unit_source=info.angle_mode_source,
        )

    pol_tags = [c.channel for c in ch_list if c.channel in CANONICAL_POLARIZATION_ORDER]
    if pol_tags:
        f1_chunks = []
        f2_chunks = []
        has_sf = any(c.channel in ("ud", "du") for c in ch_list)
        for c in ch_list:
            n_pts = len(c.intensity)
            if c.channel in ("uu", "ud"):
                f1_chunks.append(np.ones(n_pts, dtype=float))
            elif c.channel in ("dd", "du"):
                f1_chunks.append(np.zeros(n_pts, dtype=float))
            else:
                f1_chunks.append(np.full(n_pts, np.nan, dtype=float))
            if has_sf:
                if c.channel in ("uu", "du"):
                    f2_chunks.append(np.ones(n_pts, dtype=float))
                elif c.channel in ("dd", "ud"):
                    f2_chunks.append(np.zeros(n_pts, dtype=float))
                else:
                    f2_chunks.append(np.full(n_pts, np.nan, dtype=float))
        variables["Flipper1"] = ScanVariable(
            index=len(variables),
            name="Flipper1",
            label="Polarizer State",
            unit="",
            property="Polarization",
            axis=0,
            is_scanned=False,
            data=np.concatenate(f1_chunks),
            unit_source="pySAred channel",
        )
        if has_sf:
            variables["Flipper2"] = ScanVariable(
                index=len(variables),
                name="Flipper2",
                label="Analyzer State",
                unit="",
                property="Polarization",
                axis=0,
                is_scanned=False,
                data=np.concatenate(f2_chunks),
                unit_source="pySAred channel",
            )

    summary = info.summary
    run_number = _extract_run_number(info.base_name)
    if run_number is None and summary is not None and summary.input_file:
        run_number = _extract_run_number(summary.input_file)

    ch_names = [c.channel for c in ch_list if c.channel]
    ch_desc = ", ".join(ch_names) if ch_names else "unpolarized"
    lam_desc = f", λ={info.wavelength:g} Å" if info.wavelength is not None else ""
    mode_desc = info.mode if info.mode != "dat" else "reduced"
    subtitle = f"pySAred {mode_desc} ({ch_desc}) — {info.angle_mode}{lam_desc}"

    mode_parts = []
    if summary is not None and summary.reduction_mode:
        mode_parts.append(summary.reduction_mode)
    if summary is not None and summary.unpack_mode:
        mode_parts.append(summary.unpack_mode)
    meta_mode = " | ".join(mode_parts) if mode_parts else f"pySAred {mode_desc}"

    sample_size = ""
    if summary is not None:
        s_len = summary.corrections.get("Sample length", "")
        s_shape = summary.corrections.get("Sample shape", "")
        if s_len:
            sample_size = f"{s_len} mm" + (f" ({s_shape})" if s_shape else "")

    metadata = ScanMetadata(
        run_number=run_number,
        title=f"pySAred Reduced Reflectivity — {info.base_name}",
        subtitle=subtitle,
        start_time=summary.generated if summary is not None else "",
        mode=meta_mode,
        sample_size=sample_size,
    )

    source_files: list[str] = []
    for c in ch_list:
        if c.source_path and c.source_path not in source_files:
            source_files.append(c.source_path)
    if info.summary_path and info.summary_path not in source_files:
        source_files.append(info.summary_path)

    if ch_names and (len(ch_list) > 1 or info.summary_path):
        display_name = f"{info.base_name} [{', '.join(ch_names)}]"
    elif ch_list:
        display_name = Path(ch_list[0].source_path).name
    else:
        display_name = info.base_name

    return ScanData(
        file_path=file_path,
        metadata=metadata,
        variables=variables,
        motors={},
        has_detector_2d=False,
        detector_shape=None,
        detector_roi=None,
        detector_path="",
        is_reduced=True,
        reduced_info=info,
        source_files=source_files,
        display_name=display_name,
    )


def load_pysared_scan(
    dat_paths: Sequence[Path | str],
    *,
    summary_path: Path | str | None = None,
    fallback_wavelength: float = DEFAULT_REDUCED_WAVELENGTH,
    opened_via_summary: bool = False,
) -> ScanData:
    """Load one logical pySAred reduced scan (1-, 2-, or 4-channel) into a ``ScanData``."""
    summary: PySAredSummary | None = None
    resolved_summary: Path | None = None
    if summary_path is not None:
        resolved_summary = Path(summary_path).resolve()
        summary = parse_pysared_summary(resolved_summary)

    resolved_dats = [Path(p).resolve() for p in dat_paths]
    if not resolved_dats and summary is not None and resolved_summary is not None:
        resolved_dats = resolve_summary_dat_files(summary, resolved_summary.parent)
        if not resolved_dats:
            expected = ", ".join(_basename_any_os(p) for p in summary.output_files) or "(none listed)"
            raise FileNotFoundError(
                f"No companion .dat files found next to '{resolved_summary.name}'. Expected: {expected}"
            )
    if not resolved_dats:
        raise ValueError("No pySAred reduced .dat files were supplied.")

    first_parsed = parse_pysared_dat_filename(resolved_dats[0])
    if summary is None:
        found = find_companion_summary(resolved_dats[0], first_parsed)
        if found is not None:
            try:
                summary = parse_pysared_summary(found)
                resolved_summary = found
            except Exception:
                summary = None
                resolved_summary = None

    if summary is not None and summary.export_angle in ("Qz", "Degrees", "Radians"):
        angle_mode = summary.export_angle
        angle_mode_source = "pySAred summary"
    else:
        angle_mode = "Qz"
        angle_mode_source = "default (Qz; no summary file)"

    wavelength = (
        summary.wavelength
        if (summary is not None and summary.wavelength is not None and summary.wavelength > 0)
        else None
    )
    eff_wavelength = wavelength if wavelength is not None else float(fallback_wavelength)

    # Detect 1-state NR written by pySAred_EH as "_uu () SFM.dat" with "Mode: No unpacking / NR"
    is_nr_summary = bool(
        summary is not None
        and len(resolved_dats) == 1
        and (
            "no unpacking" in summary.unpack_mode.lower()
            or re.search(r"\bnr\b", summary.unpack_mode.lower()) is not None
        )
    )

    channels: dict[str, ReducedChannelData] = {}
    for dp in resolved_dats:
        parsed = parse_pysared_dat_filename(dp)
        ch_override = None if is_nr_summary else parsed.channel
        ch_data = read_pysared_dat(
            dp,
            angle_mode=angle_mode,
            wavelength=eff_wavelength,
            channel=ch_override,
        )
        if is_nr_summary:
            ch_data.channel = None
        ch_key = ch_data.channel or ""
        if ch_key in channels:
            # Disambiguate if two unpolarized/same-tag files were explicitly forced together
            suffix = 2
            while f"{ch_key}_{suffix}" in channels:
                suffix += 1
            ch_key = f"{ch_key}_{suffix}"
        channels[ch_key] = ch_data

    gkey = _group_key_for_dat(resolved_dats[0], first_parsed)
    primary_path = (
        str(resolved_summary)
        if (opened_via_summary and resolved_summary is not None)
        else str(resolved_dats[0])
    )
    info = ReducedScanInfo(
        base_name=first_parsed.base_name,
        mode=first_parsed.mode,
        db_tag=first_parsed.db_tag,
        angle_mode=angle_mode,
        angle_mode_source=angle_mode_source,
        wavelength=wavelength,
        channels=channels,
        summary=summary,
        summary_path=str(resolved_summary) if resolved_summary is not None else "",
        group_key=gkey,
    )
    return _build_scan_from_reduced_info(info, file_path=primary_path)


def merge_reduced_scans(existing: ScanData, incoming: ScanData) -> ScanData:
    """Merge additional polarization channel(s) from ``incoming`` into ``existing`` reduced scan."""
    if not (existing.is_reduced and incoming.is_reduced and existing.reduced_info and incoming.reduced_info):
        raise ValueError("Can only merge two reduced pySAred scans.")
    info_a = existing.reduced_info
    info_b = incoming.reduced_info

    summary = info_b.summary or info_a.summary
    summary_path = info_b.summary_path or info_a.summary_path
    wavelength = info_b.wavelength if info_b.wavelength is not None else info_a.wavelength
    angle_mode = info_b.angle_mode if info_b.angle_mode_source == "pySAred summary" else info_a.angle_mode
    angle_mode_source = (
        info_b.angle_mode_source
        if info_b.angle_mode_source == "pySAred summary"
        else info_a.angle_mode_source
    )
    eff_wavelength = float(wavelength) if wavelength is not None else float(DEFAULT_REDUCED_WAVELENGTH)

    def _reconcile_channel(ch: ReducedChannelData, src_wavelength: float | None) -> ReducedChannelData:
        src_eff_lam = float(src_wavelength) if src_wavelength is not None else float(DEFAULT_REDUCED_WAVELENGTH)
        if ch.angle_mode == angle_mode and abs(src_eff_lam - eff_wavelength) <= 1e-12:
            return ch
        qz, theta_deg = _convert_angles(ch.angle, angle_mode, eff_wavelength)
        return ReducedChannelData(
            channel=ch.channel,
            source_path=ch.source_path,
            angle=ch.angle.copy(),
            intensity=ch.intensity.copy(),
            uncertainty=ch.uncertainty.copy(),
            resolution=None if ch.resolution is None else ch.resolution.copy(),
            angle_mode=angle_mode,
            qz=qz,
            theta_deg=theta_deg,
        )

    merged_channels = {k: _reconcile_channel(ch, info_a.wavelength) for k, ch in info_a.channels.items()}
    for k, ch in info_b.channels.items():
        merged_channels[k] = _reconcile_channel(ch, info_b.wavelength)

    merged_info = ReducedScanInfo(
        base_name=info_a.base_name,
        mode=info_a.mode,
        db_tag=info_a.db_tag,
        angle_mode=angle_mode,
        angle_mode_source=angle_mode_source,
        wavelength=wavelength,
        channels=merged_channels,
        summary=summary,
        summary_path=summary_path,
        group_key=info_a.group_key or info_b.group_key,
    )
    return _build_scan_from_reduced_info(merged_info, file_path=existing.file_path)


__all__ = [
    "DEFAULT_REDUCED_WAVELENGTH",
    "NEXUS_EXTENSIONS",
    "ParsedDatFilename",
    "ReducedLoadGroup",
    "find_companion_summary",
    "group_input_paths",
    "is_nexus_path",
    "is_non_reflectivity_dat",
    "is_pysared_dat_path",
    "is_pysared_summary_path",
    "is_supported_scan_path",
    "load_pysared_scan",
    "merge_reduced_scans",
    "parse_pysared_dat_filename",
    "parse_pysared_summary",
    "read_pysared_dat",
    "resolve_summary_dat_files",
]
