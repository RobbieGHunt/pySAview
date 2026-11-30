"""Data models for NeXus / SuperADAM data exploration."""

from __future__ import annotations

from pySAview.core.roi_record import ROIRecord
from pySAview.core.angle_calibration import AngleCalibration
from pySAview.core.reduction.pysared import ReductionParams

from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass(frozen=True)
class NodeInfo:
    """Represents a node (Group or Dataset) in an HDF5 / NeXus file hierarchy."""

    path: str
    name: str
    kind: str  # "group" or "dataset"
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    n_children: int = 0
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class DatasetPreview:
    """Preview metadata and sampled/full data payload for a dataset."""

    path: str
    shape: tuple[int, ...]
    dtype: str
    data: np.ndarray | None = None
    text: str | None = None
    truncated: bool = False
    stats: dict[str, float] = field(default_factory=dict)
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass
class ScanVariable:
    """One measured channel/variable in entry0/data_scan/scanned_variables."""

    index: int
    name: str
    label: str
    unit: str
    property: str
    axis: int
    is_scanned: bool
    data: np.ndarray
    variance: np.ndarray | None = None
    unit_source: str = "file"


@dataclass
class MotorInfo:
    """Motor / positioner state from instrument metadata."""

    name: str
    value: float | str | None = None
    target_value: float | str | None = None
    offset_value: float | str | None = None
    units: str = ""


@dataclass
class ScanMetadata:
    """Experiment and scan metadata from NeXus entry0."""

    run_number: int | None = None
    title: str = ""
    subtitle: str = ""
    proposal: str = ""
    user: str = ""
    local_contact: str = ""
    start_time: str = ""
    end_time: str = ""
    duration: float | None = None
    mode: str = ""
    preset: float | None = None
    reactor_power: float | None = None
    sample_id: str = ""
    chemical_formula: str = ""
    sample_consistance: str = ""
    sample_mass: str = ""
    sample_size: str = ""
    surface_area: str = ""
    environment_variables: dict[str, float] = field(default_factory=dict)


@dataclass
class ReducedChannelData:
    """One polarization channel of a pre-reduced pySAred reflectivity ``.dat`` file."""

    channel: str | None  # "uu", "dd", "ud", "du", or None for unpolarized
    source_path: str
    angle: np.ndarray
    intensity: np.ndarray
    uncertainty: np.ndarray
    resolution: np.ndarray | None = None
    angle_mode: str = "Qz"  # "Qz", "Degrees", or "Radians"
    qz: np.ndarray | None = None
    theta_deg: np.ndarray | None = None


@dataclass
class PySAredSummary:
    """Parsed metadata from a pySAred_EH ``*_Data_reduction_summary.txt`` file."""

    summary_path: str
    generated: str = ""
    input_file: str = ""
    reduction_mode: str = ""
    unpack_mode: str = ""
    user_confirmed: bool | None = None
    component_order: list[str] = field(default_factory=list)
    raw_detector_frames: int | None = None
    nomad_total_steps: int | None = None
    detected_components: int | None = None
    detection_reason: str = ""
    points_per_component: dict[str, int] = field(default_factory=dict)
    monitor_source: str = ""
    output_files: list[str] = field(default_factory=list)
    wavelength: float | None = None
    wavelength_resolution: float | None = None
    distance_s1_mm: float | None = None
    distance_s2_mm: float | None = None
    distance_sample_detector_mm: float | None = None
    theta_offset_deg: float | None = None
    export_angle: str | None = None
    add_resolution_column: bool | None = None
    original_sared_resolution: bool | None = None
    remove_zeros: bool | None = None
    corrections: dict[str, str] = field(default_factory=dict)
    roi_settings: dict[str, str] = field(default_factory=dict)
    slit_values: dict[str, str] = field(default_factory=dict)
    component_stats: dict[str, dict[str, str]] = field(default_factory=dict)
    raw_text: str = ""


@dataclass
class ReducedScanInfo:
    """Container for one logical pre-reduced pySAred scan (1-, 2-, or 4-channel)."""

    base_name: str
    mode: str = "SFM"  # "SFM", "Batch", or "dat"
    db_tag: str = ""
    angle_mode: str = "Qz"  # "Qz", "Degrees", or "Radians"
    angle_mode_source: str = "default (Qz)"
    wavelength: float | None = None
    channels: dict[str, ReducedChannelData] = field(default_factory=dict)
    summary: PySAredSummary | None = None
    summary_path: str = ""
    group_key: tuple[str, str, str, str] | None = None


@dataclass
class ScanData:
    """Full parsed scan container for quick charting and analysis."""

    file_path: str
    metadata: ScanMetadata
    variables: dict[str, ScanVariable]
    motors: dict[str, MotorInfo] = field(default_factory=dict)
    has_detector_2d: bool = False
    detector_shape: tuple[int, ...] | None = None
    detector_roi: tuple[float, float, float, float] | None = None  # (x0, x1, y0, y1)
    detector_path: str = ""
    working_detector_roi: tuple[float, float, float, float] | None = None  # in-memory, scan-specific; file ROI stays unchanged

    working_roi_record: ROIRecord | None = None
    # In-memory, scan-specific detector angle calibration for α_i / α_f maps.
    angle_calibration: AngleCalibration | None = None
    # In-memory, scan-specific pySAred 1.5.3 reduction parameters (never auto-inherited).
    reduction_params: ReductionParams = field(default_factory=ReductionParams)
    # Scalar fallback horizontal slit widths (s1h, s2h) in mm from SUPERADAM/VirtualSlit.
    slit_defaults: tuple[float, float] | None = None
    # In-memory cached Y-integrated detector map (OffSpecularMap) for this scan's ROI Y window,
    # used for reversible curvature correction and background ROI integration.
    roi_y_map_cache: Any = None
    roi_y_map_bounds: tuple[int, int] | None = None
    # In-memory integrated counts for this scan's background ROI (independent 2D bounds or matched Y).
    working_bkg_counts: np.ndarray | None = None
    # Boolean mask (length n_frames) marking detector chunks written to disk (None if unknown/all written).
    written_frames: np.ndarray | None = None
    # Pre-reduced pySAred data support (read-only; never double-reduced).
    is_reduced: bool = False
    reduced_info: ReducedScanInfo | None = None
    source_files: list[str] = field(default_factory=list)
    display_name: str = ""
    # Optional HDF5 subgroup prefix and backing session path when loaded from a
    # self-contained .pysaview.h5 session file (empty for standard standalone files).
    nexus_root_group: str = ""
    nexus_source_path: str = ""

    @property
    def hdf5_backing_path(self) -> str:
        """Readable HDF5 file path (embedded session file if set, else ``file_path``)."""
        return self.nexus_source_path or self.file_path

    def all_source_paths(self) -> list[str]:
        """Return every backing read-only source file path for this scan."""
        paths: list[str] = []
        if self.file_path:
            paths.append(self.file_path)
        for p in self.source_files:
            if p and p not in paths:
                paths.append(p)
        return paths
