"""Read-only import directory discovery and incremental refresh planning."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path

from pySAview.core.models import ScanData
from pySAview.core.pysared_reader import (
    ReducedLoadGroup,
    group_input_paths,
    is_supported_scan_path,
    parse_pysared_dat_filename,
)
from pySAview.core.waterfall import waterfall_order


@dataclass(frozen=True)
class FileSnapshot:
    """Lightweight on-disk fingerprint used to detect new or modified files."""

    size: int
    mtime_ns: int


@dataclass
class FolderRefreshPlan:
    """Incremental diff between an import directory on disk and the loaded session."""

    folder: Path
    to_load: list[Path] = field(default_factory=list)
    changed_scan_keys: list[str] = field(default_factory=list)
    removed_scan_keys: list[str] = field(default_factory=list)
    new_count: int = 0
    updated_count: int = 0
    unchanged_count: int = 0
    removed_count: int = 0

    @property
    def has_changes(self) -> bool:
        """True when any file needs to be imported, reloaded, or removed."""
        return bool(self.to_load or self.removed_scan_keys)


def normalize_path_key(path: Path | str) -> str:
    """Return a canonical, OS-case-normalized resolved path key for comparisons."""
    return os.path.normcase(str(Path(path).resolve()))


def stat_file(path: Path | str) -> FileSnapshot | None:
    """Return a read-only ``FileSnapshot`` for ``path``, or ``None`` if inaccessible."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return FileSnapshot(size=int(st.st_size), mtime_ns=int(st.st_mtime_ns))


def snapshot_paths(paths: Iterable[Path | str]) -> dict[str, FileSnapshot]:
    """Capture current on-disk snapshots keyed by ``normalize_path_key``."""
    out: dict[str, FileSnapshot] = {}
    for p in paths:
        snap = stat_file(p)
        if snap is not None:
            out[normalize_path_key(p)] = snap
    return out


def is_direct_child(path: Path | str, folder: Path | str) -> bool:
    """True when ``path`` resides directly inside ``folder`` (non-recursive)."""
    try:
        parent = Path(path).resolve().parent
        root = Path(folder).resolve()
        return os.path.normcase(str(parent)) == os.path.normcase(str(root))
    except OSError:
        return False


def scan_belongs_to_folder(scan: ScanData, folder: Path | str) -> bool:
    """True when any backing source file of ``scan`` is a direct child of ``folder``."""
    return any(is_direct_child(p, folder) for p in scan.all_source_paths())


def discover_import_folder_files(folder: Path | str) -> list[Path]:
    """Discover all supported scan files directly inside ``folder`` in deterministic order.

    Non-recursive: ignores subdirectories, hidden dotfiles (e.g. macOS ``._*``),
    exports, images, plain text files, and pySAred auxiliary 2D/monitor exports.
    """
    root = Path(folder).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Import directory does not exist: {root}")

    from pySAview.core.session_file import is_session_path

    candidates: list[Path] = []
    for entry in root.iterdir():
        if entry.name.startswith("."):
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        if is_supported_scan_path(entry) and not is_session_path(entry):
            candidates.append(entry.resolve())

    # Sort deterministically by filename before applying waterfall scan-number ordering.
    candidates.sort(key=lambda p: p.name.lower())
    return list(waterfall_order(candidates))


def _safe_dat_channel(path: Path) -> str | None:
    try:
        return parse_pysared_dat_filename(path).channel
    except ValueError:
        return None


def _all_snapshots_match(
    paths: Iterable[Path],
    file_snapshots: Mapping[str, FileSnapshot],
) -> bool:
    for p in paths:
        curr = stat_file(p)
        if curr is None:
            return False
        prev = file_snapshots.get(normalize_path_key(p))
        if prev is None or curr != prev:
            return False
    return True


def plan_folder_refresh(
    folder: Path | str,
    loaded_scans: Mapping[str, ScanData],
    file_snapshots: Mapping[str, FileSnapshot],
) -> FolderRefreshPlan:
    """Compare ``folder`` against ``loaded_scans`` and ``file_snapshots``.

    - New scan files/groups are queued in ``to_load``.
    - Existing scans whose file size, modification time, or reduced-group
      membership changed are queued in ``to_load`` and recorded in
      ``changed_scan_keys`` so stale handles are released before re-import.
    - Unchanged scans are skipped completely.
    - Scans residing in ``folder`` whose backing files disappeared are recorded
      in ``removed_scan_keys``; scans loaded from outside ``folder`` are untouched.
    """
    root = Path(folder).resolve()
    plan = FolderRefreshPlan(folder=root)

    discovered = discover_import_folder_files(root)
    specs = group_input_paths(discovered, local_summary_only=True)

    folder_loaded_keys: set[str] = {
        key for key, scan in loaded_scans.items() if scan_belongs_to_folder(scan, root)
    }

    nexus_by_norm: dict[str, str] = {}
    reduced_entries: list[tuple[str, ScanData, set[str], str]] = []
    for key, scan in loaded_scans.items():
        if scan.is_reduced:
            norms = {normalize_path_key(p) for p in scan.all_source_paths()}
            sum_norm = (
                normalize_path_key(scan.reduced_info.summary_path)
                if (scan.reduced_info is not None and scan.reduced_info.summary_path)
                else ""
            )
            reduced_entries.append((key, scan, norms, sum_norm))
        elif key:
            nexus_by_norm[normalize_path_key(key)] = key

    matched_keys: set[str] = set()

    for kind, payload in specs:
        if kind == "nexus":
            p = Path(payload).resolve()
            norm = normalize_path_key(p)
            existing_key = nexus_by_norm.get(norm)
            if existing_key is None:
                plan.to_load.append(p)
                plan.new_count += 1
            else:
                matched_keys.add(existing_key)
                if _all_snapshots_match((p,), file_snapshots):
                    plan.unchanged_count += 1
                else:
                    plan.to_load.append(p)
                    if existing_key not in plan.changed_scan_keys:
                        plan.changed_scan_keys.append(existing_key)
                    plan.updated_count += 1
            continue

        # Grouped pySAred reduced scan
        group: ReducedLoadGroup = payload
        dat_paths = [
            Path(dp).resolve()
            for dp in group.dat_paths
            if Path(dp).is_file() and is_direct_child(dp, root)
        ]
        if not dat_paths:
            # Skip orphaned summary files that do not currently have any companion .dat file on disk.
            continue
        summary_path = (
            Path(group.summary_path).resolve()
            if (group.summary_path is not None and Path(group.summary_path).is_file())
            else None
        )
        group_paths = list(
            dict.fromkeys(dat_paths + ([summary_path] if summary_path is not None else []))
        )
        group_norms = {normalize_path_key(p) for p in group_paths}
        dat_norms = {normalize_path_key(p) for p in dat_paths}
        sum_norm = normalize_path_key(summary_path) if summary_path is not None else ""
        group_has_pol = any(_safe_dat_channel(dp) is not None for dp in dat_paths)

        matching: list[str] = []
        for ek, es, e_norms, e_sum_norm in reduced_entries:
            if sum_norm and e_sum_norm and sum_norm == e_sum_norm:
                matching.append(ek)
                continue
            if dat_norms & e_norms:
                matching.append(ek)
                continue
            if (
                group.group_key is not None
                and es.reduced_info is not None
                and es.reduced_info.group_key == group.group_key
                and group_has_pol
                and any(c.channel for c in es.reduced_info.channels.values())
            ):
                matching.append(ek)

        if not matching:
            plan.to_load.extend(group_paths)
            plan.new_count += 1
            continue

        matched_keys.update(matching)
        is_unchanged = False
        if len(matching) == 1:
            ek = matching[0]
            es = loaded_scans[ek]
            loaded_norms = {normalize_path_key(p) for p in es.all_source_paths()}
            if loaded_norms == group_norms and _all_snapshots_match(group_paths, file_snapshots):
                is_unchanged = True

        if is_unchanged:
            plan.unchanged_count += 1
        else:
            plan.to_load.extend(group_paths)
            for ek in matching:
                if ek not in plan.changed_scan_keys:
                    plan.changed_scan_keys.append(ek)
            plan.updated_count += 1

    plan.to_load = list(dict.fromkeys(plan.to_load))
    for key in loaded_scans:
        if key in folder_loaded_keys and key not in matched_keys:
            plan.removed_scan_keys.append(key)
    plan.removed_count = len(plan.removed_scan_keys)
    return plan


__all__ = [
    "FileSnapshot",
    "FolderRefreshPlan",
    "discover_import_folder_files",
    "is_direct_child",
    "normalize_path_key",
    "plan_folder_refresh",
    "scan_belongs_to_folder",
    "snapshot_paths",
    "stat_file",
]
