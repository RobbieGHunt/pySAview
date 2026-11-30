"""Detector X pixel -> exit angle calibration for off-specular α_i / α_f maps.

Geometry (displayed detector coordinates, X = raw axis 1)::

    α_i = θ

Two calibration modes are supported on :class:`AngleCalibration`:

1. ``"transmitted_beam"`` (default — data-driven linear scale; legacy alias ``"direct_beam"`` accepted)::

       α_f(x) = (2θ − θ) + sign · (x − x₀) · deg_per_pixel

   * ``deg_per_pixel`` comes from the **transmitted beam** visible inside the
     reflectometry scan itself (NOT a separate direct-beam reference scan).
     With the sample in the beam, the unreflected transmitted portion passes
     the sample at lab angle 0, i.e. at an angular offset −2θ from the
     detector reference direction. Its pixel position therefore moves linearly
     with 2θ; the fitted slope (px per degree of 2θ) gives degrees per pixel
     and the direction of X (``sign``).
   * Low-2θ exclusion (default ``min_tth = 0.40°``): below ~0.40°, grazing-angle
     sample masking shifts the transmitted-beam centroid toward the specular
     ridge (Gibaud, Vignaud & Sinha 1993, *Acta Cryst.* A49, Eq. 13 & Fig. 4)
     and the transmitted beam overlaps and contaminates the specular ROI.
   * Active-detector-edge exclusion (default ``edge_margin = 20`` px): peaks
     within ``edge_margin`` of the array borders, or within ``edge_margin`` of a
     data-detected internal active-cathode cutoff (such as SuperADAM's TDC edge
     near x ≈ 912 px inside a 1024 px readout), are excluded so clipped beam
     tails cannot pull the linear fit.
   * ``x₀`` is the pixel of exit angle 2θ − θ. It is taken from the specular
     peak (α_f = α_i in a specular scan), preferring frames with
     |2θ| ≥ ``min_tth`` so low-angle transmitted-beam overlap does not bias ``x₀``.
   * No sample-to-detector distance is needed. With the known detector width
     (``DETECTOR_WIDTH_MM`` over the X pixels) the distance the calibration
     implies is L = p / tan(Δ) (:func:`implied_distance_mm`), shown for checking.

2. ``"pysared"`` (classic ``pySAred`` flat-detector manual geometry)::

       mm_per_pix = detector_width_mm / nx
       α_f(x)     = (2θ − θ) + sign · degrees(arctan((x − x₀) · mm_per_pix / L))

   Matches ``pySAred`` (``L`` defaulting to ``2500.0`` mm and detector width
   defaulting to ``300.0`` mm). :func:`pixel_for_alpha_f_offset` provides the
   exact inverse (linear in ``transmitted_beam`` mode, ``tan`` in ``pysared`` mode).

Each scan holds its own calibration (in memory, like its ROI). Nothing is
written to measurement files.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np


CalibrationMode = Literal["transmitted_beam", "pysared"]
_CALIBRATION_MODE_ALIASES: dict[str, CalibrationMode] = {
    "transmitted_beam": "transmitted_beam",
    "direct_beam": "transmitted_beam",  # Backward-compatible alias for older sessions/callers
    "pysared": "pysared",
}

DETECTOR_WIDTH_MM = 300.0  # SuperADAM 2D detector active area is 300 mm × 300 mm
PYSARED_DEFAULT_DISTANCE_MM = 2500.0  # Classic pySAred default sample-to-detector distance (mm)


def _validate_positive_finite(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be a positive finite number")
    val = float(value)
    if not (np.isfinite(val) and val > 0):
        raise ValueError(f"{label} must be a positive finite number")
    return val


def _validate_finite(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be finite")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{label} must be finite")
    return val


def _validate_sign(sign: int) -> int:
    if isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1):
        raise ValueError("Direction sign must be +1 or −1")
    return int(sign)


def _validate_mode(mode: str) -> CalibrationMode:
    canonical = _CALIBRATION_MODE_ALIASES.get(mode)
    if canonical is None:
        raise ValueError("Calibration mode must be 'transmitted_beam' or 'pysared'")
    return canonical


def _validate_nx(nx: int) -> int:
    if isinstance(nx, (bool, np.bool_)) or not isinstance(nx, (int, np.integer)) or int(nx) <= 0:
        raise ValueError("Number of pixels must be a positive integer")
    return int(nx)


def pixel_pitch_mm(n_pixels: int, width_mm: float = DETECTOR_WIDTH_MM) -> float:
    """Pixel spacing (mm) of a detector ``width_mm`` wide read out in ``n_pixels``."""
    n = _validate_nx(n_pixels)
    width = _validate_positive_finite(width_mm, "Detector width")
    return width / n


def implied_distance_mm(deg_per_pixel: float, pitch_mm: float) -> float:
    """Sample-to-detector distance at which one pixel at the detector normal subtends Δ.

        L = p / tan(Δ)

    Δ comes from the data (transmitted-beam fit or manual), so this is a derived
    check value: it is not used in any angle or Q conversion in
    ``transmitted_beam`` mode.
    """
    return pitch_mm / np.tan(np.radians(deg_per_pixel))


def effective_deg_per_pixel(
    distance_mm: float,
    nx: int,
    detector_width_mm: float = DETECTOR_WIDTH_MM,
) -> float:
    """Effective small-angle degrees per pixel at the detector normal.

        Δ = degrees(arctan((detector_width_mm / nx) / distance_mm))
    """
    dist = _validate_positive_finite(distance_mm, "Sample-to-detector distance")
    pitch = pixel_pitch_mm(nx, detector_width_mm)
    return float(np.degrees(np.arctan(pitch / dist)))


class CalibrationError(ValueError):
    """The data do not support an automatic calibration; a manual value is needed."""


@dataclass(frozen=True)
class TransmittedBeamFit:
    """Linear fit of the transmitted-beam pixel position against 2θ.

    Fits the unreflected **transmitted beam** streak visible on the 2D detector
    during a reflectometry scan (sample in the beam) — *not* a separate
    sample-out direct-beam reference scan.
    """

    slope_px_per_deg: float
    intercept_px: float
    rms_px: float
    frames: np.ndarray  # frame indices used in the fit
    positions_px: np.ndarray  # fitted-to centroid positions for those frames
    tth: np.ndarray
    min_tth_used: float | None = None
    max_tth_used: float | None = None
    excluded_low_tth: int = 0
    excluded_edge: int = 0
    detected_edge_px: float | None = None

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, TransmittedBeamFit):
            return NotImplemented
        return (
            self.slope_px_per_deg == other.slope_px_per_deg
            and self.intercept_px == other.intercept_px
            and self.rms_px == other.rms_px
            and np.array_equal(self.frames, other.frames)
            and np.array_equal(self.positions_px, other.positions_px, equal_nan=True)
            and np.array_equal(self.tth, other.tth, equal_nan=True)
            and self.min_tth_used == other.min_tth_used
            and self.max_tth_used == other.max_tth_used
            and self.excluded_low_tth == other.excluded_low_tth
            and self.excluded_edge == other.excluded_edge
            and self.detected_edge_px == other.detected_edge_px
        )

    @property
    def deg_per_pixel(self) -> float:
        return 1.0 / abs(self.slope_px_per_deg)

    @property
    def sign(self) -> int:
        # The transmitted beam sits at lower α_f than the reflected beam; if it
        # moves to larger X as 2θ grows, α_f decreases with X.
        return -1 if self.slope_px_per_deg > 0 else 1

    def position_at(self, tth) -> np.ndarray:
        return self.intercept_px + self.slope_px_per_deg * np.asarray(tth, dtype=float)


# Backward-compatible alias for older code/tests referencing the former name.
DirectBeamFit = TransmittedBeamFit


@dataclass(frozen=True)
class AngleCalibration:
    deg_per_pixel: float
    x0: float
    sign: int  # +1: α_f increases with displayed X; −1: decreases
    fit: TransmittedBeamFit | None = None
    deg_per_pixel_source: str = "transmitted-beam fit"
    x0_source: str = "specular peak"
    fit_y_rows: tuple[int, int] | None = None  # detector Y rows integrated for the fit
    mode: CalibrationMode = "transmitted_beam"
    sample_detector_distance_mm: float = PYSARED_DEFAULT_DISTANCE_MM
    detector_width_mm: float = DETECTOR_WIDTH_MM

    def __post_init__(self):
        _validate_positive_finite(self.deg_per_pixel, "Degrees per pixel")
        _validate_finite(self.x0, "Reference pixel x₀")
        _validate_sign(self.sign)
        object.__setattr__(self, "mode", _validate_mode(self.mode))
        _validate_positive_finite(self.sample_detector_distance_mm, "Sample-to-detector distance")
        _validate_positive_finite(self.detector_width_mm, "Detector width")

    @classmethod
    def from_pysared(
        cls,
        distance_mm: float = PYSARED_DEFAULT_DISTANCE_MM,
        x0: float = 0.0,
        sign: int = -1,
        detector_width_mm: float = DETECTOR_WIDTH_MM,
        nx: int = 1024,
        fit: TransmittedBeamFit | None = None,
        *,
        x0_source: str = "manual",
        fit_y_rows: tuple[int, int] | None = None,
    ) -> AngleCalibration:
        """Build a calibration using classic ``pySAred`` flat-detector ``arctan`` geometry.

        Computes the effective small-angle scale
        ``deg_per_pixel = degrees(arctan((detector_width_mm / nx) / distance_mm))``
        so ``deg_per_pixel`` remains positive and valid for display step
        formatting and small-angle checks.
        """
        dist = _validate_positive_finite(distance_mm, "Sample-to-detector distance")
        width = _validate_positive_finite(detector_width_mm, "Detector width")
        x0_val = _validate_finite(x0, "Reference pixel x₀")
        sign_val = _validate_sign(sign)
        dpp = effective_deg_per_pixel(dist, nx, width)
        return cls(
            deg_per_pixel=dpp,
            x0=x0_val,
            sign=sign_val,
            fit=fit,
            deg_per_pixel_source="pySAred geometry",
            x0_source=x0_source,
            fit_y_rows=fit_y_rows,
            mode="pysared",
            sample_detector_distance_mm=dist,
            detector_width_mm=width,
        )

    def with_manual(self, *, deg_per_pixel=None, x0=None, sign=None) -> AngleCalibration:
        """Independent copy with user overrides; the fit is kept for reference."""
        changes = {}
        if deg_per_pixel is not None:
            dpp = _validate_positive_finite(deg_per_pixel, "Degrees per pixel")
            if dpp != self.deg_per_pixel:
                changes.update(deg_per_pixel=dpp, deg_per_pixel_source="manual")
        if x0 is not None:
            x0_val = _validate_finite(x0, "Reference pixel x₀")
            if x0_val != self.x0:
                changes.update(x0=x0_val, x0_source="manual")
        if sign is not None:
            sign_val = _validate_sign(sign)
            if sign_val != self.sign:
                changes.update(sign=sign_val)
        return replace(self, **changes) if changes else self

    def with_pysared(
        self,
        *,
        distance_mm: float | None = None,
        detector_width_mm: float | None = None,
        x0: float | None = None,
        sign: int | None = None,
        nx: int = 1024,
    ) -> AngleCalibration:
        """Independent copy in ``pysared`` geometry mode; preserves ``fit`` and ``fit_y_rows``."""
        dist = (
            self.sample_detector_distance_mm
            if distance_mm is None
            else _validate_positive_finite(distance_mm, "Sample-to-detector distance")
        )
        width = (
            self.detector_width_mm
            if detector_width_mm is None
            else _validate_positive_finite(detector_width_mm, "Detector width")
        )
        dpp = effective_deg_per_pixel(dist, nx, width)
        new_x0 = self.x0
        new_x0_source = self.x0_source
        if x0 is not None:
            x0_val = _validate_finite(x0, "Reference pixel x₀")
            if x0_val != self.x0:
                new_x0 = x0_val
                new_x0_source = "manual"
        new_sign = self.sign if sign is None else _validate_sign(sign)
        return replace(
            self,
            mode="pysared",
            deg_per_pixel=dpp,
            deg_per_pixel_source="pySAred geometry",
            x0=new_x0,
            x0_source=new_x0_source,
            sign=new_sign,
            sample_detector_distance_mm=dist,
            detector_width_mm=width,
        )

    def with_mode(
        self,
        mode: CalibrationMode | Literal["direct_beam"],
        *,
        nx: int = 1024,
        deg_per_pixel: float | None = None,
        distance_mm: float | None = None,
        detector_width_mm: float | None = None,
        x0: float | None = None,
        sign: int | None = None,
    ) -> AngleCalibration:
        """Return an independent copy switched to ``mode`` (``'transmitted_beam'`` or ``'pysared'``).

        Legacy alias ``'direct_beam'`` is also accepted and normalized to
        ``'transmitted_beam'``. Preserves ``fit``, ``fit_y_rows``, ``x0``,
        ``sign``, and remembered ``sample_detector_distance_mm`` /
        ``detector_width_mm``. When switching from ``'pysared'`` back to
        ``'transmitted_beam'`` without an explicit ``deg_per_pixel``, restores
        ``fit.deg_per_pixel`` if a fit is stored.
        """
        target = _validate_mode(mode)
        if target == "pysared":
            if deg_per_pixel is not None:
                raise ValueError(
                    "deg_per_pixel cannot be overridden directly in 'pysared' mode; "
                    "set distance_mm and/or detector_width_mm instead"
                )
            return self.with_pysared(
                distance_mm=distance_mm,
                detector_width_mm=detector_width_mm,
                x0=x0,
                sign=sign,
                nx=nx,
            )

        changes: dict[str, object] = {}
        if self.mode != "transmitted_beam":
            changes["mode"] = "transmitted_beam"
        if deg_per_pixel is not None:
            dpp = _validate_positive_finite(deg_per_pixel, "Degrees per pixel")
            if self.mode == "pysared" or dpp != self.deg_per_pixel:
                changes["deg_per_pixel"] = dpp
                changes["deg_per_pixel_source"] = "manual"
        elif self.mode == "pysared":
            if self.fit is not None:
                changes["deg_per_pixel"] = float(self.fit.deg_per_pixel)
                changes["deg_per_pixel_source"] = "transmitted-beam fit"
            elif self.deg_per_pixel_source == "pySAred geometry":
                changes["deg_per_pixel_source"] = "manual"
        if distance_mm is not None:
            changes["sample_detector_distance_mm"] = _validate_positive_finite(
                distance_mm, "Sample-to-detector distance"
            )
        if detector_width_mm is not None:
            changes["detector_width_mm"] = _validate_positive_finite(detector_width_mm, "Detector width")
        if x0 is not None:
            x0_val = _validate_finite(x0, "Reference pixel x₀")
            if x0_val != self.x0:
                changes["x0"] = x0_val
                changes["x0_source"] = "manual"
        if sign is not None:
            sign_val = _validate_sign(sign)
            if sign_val != self.sign:
                changes["sign"] = sign_val
        return replace(self, **changes) if changes else self

    def distance_mm(self, pitch_mm: float | None = None) -> float:
        """Sample-to-detector distance (mm).

        In ``transmitted_beam`` mode, returns the implied check distance
        ``L = p / tan(Δ)`` from ``deg_per_pixel`` and ``pitch_mm`` (see
        :func:`implied_distance_mm`). In ``pysared`` mode, returns the
        configured :attr:`sample_detector_distance_mm`.
        """
        if self.mode == "pysared":
            return float(self.sample_detector_distance_mm)
        if pitch_mm is None:
            raise ValueError("pitch_mm is required to compute implied distance in 'transmitted_beam' mode")
        return implied_distance_mm(self.deg_per_pixel, pitch_mm)

    def describe(self, pitch_mm: float | None = None) -> str:
        if self.mode == "pysared":
            text = (
                f"pySAred geometry: L = {self.sample_detector_distance_mm:.6g} mm, "
                f"detector width = {self.detector_width_mm:.6g} mm, "
                f"x₀ = {self.x0:.1f} px ({self.x0_source}), "
                f"α_f {'increases' if self.sign > 0 else 'decreases'} with X"
            )
            if pitch_mm is not None:
                eff_dpp = float(np.degrees(np.arctan(pitch_mm / self.sample_detector_distance_mm)))
                text += f" | Effective scale {eff_dpp:.5f}°/px (pixel {pitch_mm:.4f} mm)"
            else:
                text += f" | Effective scale {self.deg_per_pixel:.5f}°/px"
        else:
            text = (
                f"{self.deg_per_pixel:.5f}°/px ({self.deg_per_pixel_source}), "
                f"x₀ = {self.x0:.1f} px ({self.x0_source}), "
                f"α_f {'increases' if self.sign > 0 else 'decreases'} with X"
            )
            if pitch_mm is not None:
                text += (
                    f" | Implied sample–detector distance {self.distance_mm(pitch_mm):.0f} mm "
                    f"(pixel {pitch_mm:.4f} mm)"
                )
        if self.fit is not None:
            tth_lo = self.fit.min_tth_used
            tth_hi = self.fit.max_tth_used
            if (tth_lo is None or tth_hi is None) and self.fit.tth.size:
                tth_lo = float(np.min(self.fit.tth))
                tth_hi = float(np.max(self.fit.tth))
            tth_span = (
                f" (2θ {tth_lo:.2f}°–{tth_hi:.2f}°)"
                if tth_lo is not None and tth_hi is not None
                else ""
            )
            text += (
                f" | Transmitted-beam fit: {abs(self.fit.slope_px_per_deg):.2f} px/° over "
                f"{self.fit.frames.size} frames{tth_span}, rms {self.fit.rms_px:.2f} px"
            )
        if self.fit_y_rows is not None:
            text += f" | fitted on Y rows [{self.fit_y_rows[0]}, {self.fit_y_rows[1]})"

        return text


def _validate_tth_bounds(min_tth: float, max_tth: float | None = None) -> tuple[float, float | None]:
    if isinstance(min_tth, bool) or not (np.isfinite(min_tth) and min_tth >= 0):
        raise ValueError("min_tth must be a finite non-negative angle in degrees")
    lo = float(min_tth)
    if max_tth is not None:
        if isinstance(max_tth, bool) or not (np.isfinite(max_tth) and max_tth > lo):
            raise ValueError("max_tth must be finite and strictly greater than min_tth")
        return lo, float(max_tth)
    return lo, None


def _validate_edge_margin(edge_margin: int) -> int:
    if isinstance(edge_margin, bool) or not isinstance(edge_margin, (int, np.integer)):
        raise ValueError("edge_margin must be a non-negative integer")
    margin = int(edge_margin)
    if margin < 0:
        raise ValueError("edge_margin must be non-negative")
    return margin


def _validate_written(written: np.ndarray | None) -> np.ndarray | None:
    if written is None:
        return None
    arr = np.asarray(written, dtype=bool)
    if arr.ndim != 1:
        raise ValueError("written mask must be a 1D boolean array")
    return arr


def _find_transmitted_beam_candidates(
    counts: np.ndarray,
    tth: np.ndarray,
    exclude: tuple[float, float],
    *,
    min_tth: float = 0.40,
    max_tth: float | None = None,
    min_counts: float = 50.0,
    contrast: float = 8.0,
    min_window_sum: float = 0.0,
    half_width: int = 6,
    edge_margin: int = 20,
    written: np.ndarray | None = None,
    side: Literal["both", "left", "right"] = "both",
) -> tuple[np.ndarray, np.ndarray, int, dict[int, int]]:
    min_tth, max_tth = _validate_tth_bounds(min_tth, max_tth)
    edge_margin = _validate_edge_margin(edge_margin)
    written_arr = _validate_written(written)
    if side not in ("both", "left", "right"):
        raise ValueError("side must be 'both', 'left', or 'right'")
    counts = np.asarray(counts, dtype=float)
    tth = np.asarray(tth, dtype=float)
    nx = counts.shape[1]
    if nx == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=float), 0, {}

    lo, hi = int(np.floor(min(exclude))), int(np.ceil(max(exclude)))
    lo_c, hi_c = max(lo, 0), max(hi, 0)
    x = np.arange(nx, dtype=float) + 0.5  # pixel i spans [i, i + 1)
    n = min(counts.shape[0], tth.size)
    if written_arr is not None:
        n = min(n, written_arr.size)

    frames: list[int] = []
    positions: list[float] = []
    excluded_low_tth = 0
    border_peaks: dict[int, int] = {}

    for i in range(n):
        if written_arr is not None and not written_arr[i]:
            continue
        if not np.isfinite(tth[i]):
            continue
        angle = abs(tth[i])
        if angle < min_tth:
            excluded_low_tth += 1
            continue
        if max_tth is not None and angle > max_tth:
            continue
        profile = np.nan_to_num(counts[i], nan=0.0, posinf=0.0, neginf=0.0)
        outside = profile.copy()
        if side == "left":
            outside[lo_c:] = 0.0
        elif side == "right":
            outside[:hi_c] = 0.0
        else:
            outside[lo_c:hi_c] = 0.0
        j = int(np.argmax(outside))
        peak = outside[j]
        if peak < min_counts or peak < contrast * (np.median(profile) + 1.0):
            continue
        if j < edge_margin or j >= nx - edge_margin:
            border_peaks[i] = j
            continue
        a, b = max(j - half_width, 0), min(j + half_width + 1, nx)
        if a < hi and b > lo:  # peak touching the specular band: not separable
            continue
        # Subtract local sideband background outside [a, b) and outside the specular band [lo, hi).
        flanks = []
        left_start = max(0, a - 12)
        if a > left_start:
            left_idx = np.arange(left_start, a)
            left_idx = left_idx[(left_idx < lo) | (left_idx >= hi)]
            if left_idx.size:
                flanks.append(profile[left_idx])
        right_stop = min(nx, b + 12)
        if right_stop > b:
            right_idx = np.arange(b, right_stop)
            right_idx = right_idx[(right_idx < lo) | (right_idx >= hi)]
            if right_idx.size:
                flanks.append(profile[right_idx])
        local_bg = float(np.median(np.concatenate(flanks))) if flanks else float(np.median(profile))
        w = np.clip(outside[a:b] - local_bg, 0.0, None)
        if w.sum() <= 0:
            w = np.clip(outside[a:b], 0.0, None)
        w_sum = float(w.sum())
        if w_sum <= 0 or w_sum < min_window_sum:
            continue
        frames.append(i)
        positions.append(float(np.sum(x[a:b] * w) / w_sum))

    return (
        np.asarray(frames, dtype=int),
        np.asarray(positions, dtype=float),
        excluded_low_tth,
        border_peaks,
    )


def find_transmitted_beam(
    counts: np.ndarray,
    tth: np.ndarray,
    exclude: tuple[float, float],
    *,
    min_tth: float = 0.40,
    max_tth: float | None = None,
    min_counts: float = 50.0,
    contrast: float = 8.0,
    half_width: int = 6,
    edge_margin: int = 20,
    written: np.ndarray | None = None,
):
    """Per-frame centroid (pixel-centre coordinates) of the transmitted-beam peak outside the specular band.

    Locates the unreflected **transmitted beam** passing past/through the sample
    during a reflectometry scan (not a separate direct-beam scan). Below
    ``min_tth`` (default 0.40°), grazing-angle sample masking shifts the
    transmitted-beam centre toward the specular ridge (Gibaud, Vignaud & Sinha
    1993, *Acta Cryst.* A49, Eq. 13 & Fig. 4) and the transmitted beam
    overlaps/contaminates the specular ROI, so those frames are excluded.
    Candidate peaks within ``edge_margin`` pixels of the detector array borders
    and unwritten frames (``written[i] == False``) are also skipped.

    A frame contributes only if the peak is well above the frame's background
    (``contrast`` × median + 1 counts) and has at least ``min_counts``. The
    centroid is weighted after subtracting a local sideband median background.
    Returns ``(frame indices, centroid pixels)``.
    """
    frames, positions, _, _ = _find_transmitted_beam_candidates(
        counts,
        tth,
        exclude,
        min_tth=min_tth,
        max_tth=max_tth,
        min_counts=min_counts,
        contrast=contrast,
        half_width=half_width,
        edge_margin=edge_margin,
        written=written,
    )
    return frames, positions


def _fit_transmitted_beam_pass(
    counts: np.ndarray,
    tth: np.ndarray,
    exclude: tuple[float, float],
    *,
    min_frames: int,
    reject_px: float,
    min_tth: float,
    max_tth: float | None,
    min_counts: float,
    contrast: float,
    min_window_sum: float,
    half_width: int,
    edge_margin: int,
    written_arr: np.ndarray | None,
    side: Literal["both", "left", "right"],
    trim_internal_edge: bool = True,
    require_away_from_specular: bool = False,
    min_span_px: float = 0.0,
    min_slope_px_per_deg: float = 0.0,
    max_rms_px: float | None = None,
    min_distinct_tth: int = 2,
) -> TransmittedBeamFit:
    frames, pos, excluded_low_tth, border_peaks = _find_transmitted_beam_candidates(
        counts,
        tth,
        exclude,
        min_tth=min_tth,
        max_tth=max_tth,
        min_counts=min_counts,
        contrast=contrast,
        min_window_sum=min_window_sum,
        half_width=half_width,
        edge_margin=edge_margin,
        written=written_arr,
        side=side,
    )
    nx = counts.shape[1]
    x_mid = 0.5 * (float(min(exclude)) + float(max(exclude)))
    max_intercept_offset = max(80.0, 0.25 * nx)

    def _refine_line(
        init_slope: float,
        init_intercept: float,
        init_keep: np.ndarray | None = None,
    ) -> tuple[float, float, np.ndarray]:
        sl, ic = float(init_slope), float(init_intercept)
        kp = (
            np.ones(frames.size, dtype=bool)
            if init_keep is None
            else np.asarray(init_keep, dtype=bool).copy()
        )
        for it in range(10):
            if kp.sum() < min_frames:
                break
            resid = pos - (ic + sl * t_all)
            rk = resid[kp]
            sigma = 1.4826 * np.median(np.abs(rk - np.median(rk)))
            new_kp = np.abs(resid) <= max(reject_px, 3.0 * sigma)
            if new_kp.sum() < min_frames or np.ptp(t_all[new_kp]) <= 0:
                kp = new_kp
                break
            tx = t_all[new_kp]
            tx_mean = float(np.mean(tx))
            dx = tx - tx_mean
            denom = float(np.dot(dx, dx))
            if denom <= 0.0:
                kp = new_kp
                break
            px = pos[new_kp]
            px_mean = float(np.mean(px))
            sl = float(np.dot(dx, px - px_mean) / denom)
            ic = px_mean - sl * tx_mean
            if np.array_equal(new_kp, kp) and (init_keep is None or it > 0):
                break
            kp = new_kp
        return float(sl), float(ic), kp

    slope = intercept = np.nan
    keep = np.zeros(frames.size, dtype=bool)
    t_all = tth[frames]
    if frames.size >= min_frames and np.ptp(t_all) > 0:
        # Theil–Sen start: median pairwise slope is not dragged by a few strong outliers.
        i, j = np.triu_indices(frames.size, k=1)
        dt = t_all[j] - t_all[i]
        ok = dt != 0
        if np.any(ok):
            cand_slopes = (pos[j] - pos[i])[ok] / dt[ok]
            slope = float(np.median(cand_slopes))
            intercept = float(np.median(pos - slope * t_all))
            slope, intercept, keep = _refine_line(slope, intercept)

            # When a competing cluster (e.g. a Yoneda wing or diffuse band) outnumbers
            # the transmitted-beam pairs in Theil-Sen, use deterministic pairwise-line
            # consensus restricted to physically diverging streaks.
            t_round = np.round(t_all, 4)
            need_consensus = (
                keep.sum() < min_frames
                or not np.any(keep)
                or not np.isfinite(slope)
                or slope == 0
                or not np.isfinite(1.0 / abs(slope))
                or np.ptp(pos[keep]) < max(min_span_px, 1e-9)
                or abs(slope) < min_slope_px_per_deg
                or (min_distinct_tth > 1 and np.unique(t_round[keep]).size < min_distinct_tth)
            )
            if not need_consensus and max_rms_px is not None:
                pred_k = intercept + slope * t_all[keep]
                if float(np.sqrt(np.mean((pos[keep] - pred_k) ** 2))) > max_rms_px:
                    need_consensus = True
            if not need_consensus and require_away_from_specular:
                t_abs_k = np.abs(t_all[keep])
                pred_k = intercept + slope * t_all[keep]
                d_lo = abs(float(pred_k[int(np.argmin(t_abs_k))]) - x_mid)
                d_hi = abs(float(pred_k[int(np.argmax(t_abs_k))]) - x_mid)
                if d_hi <= d_lo + 2.0 or abs(intercept - x_mid) > max_intercept_offset:
                    need_consensus = True

            if need_consensus and require_away_from_specular:
                # Cap pair evaluations deterministically for very large scans.
                if frames.size > 96:
                    sub = np.linspace(0, frames.size - 1, 96, dtype=int)
                    pi, pj = np.triu_indices(sub.size, k=1)
                    ia, ib = sub[pi], sub[pj]
                else:
                    ia, ib = i, j
                dt_p = t_all[ib] - t_all[ia]
                valid_p = np.abs(dt_p) > 1e-6
                if np.any(valid_p):
                    ia, ib, dt_p = ia[valid_p], ib[valid_p], dt_p[valid_p]
                    sl_p = (pos[ib] - pos[ia]) / dt_p
                    ic_p = pos[ia] - sl_p * t_all[ia]
                    # Pair must diverge from specular and extrapolate near x_mid at 2θ = 0.
                    d_a = np.abs(pos[ia] - x_mid)
                    d_b = np.abs(pos[ib] - x_mid)
                    t_a = np.abs(t_all[ia])
                    t_b = np.abs(t_all[ib])
                    diverging = ((t_b > t_a) & (d_b > d_a)) | ((t_a > t_b) & (d_a > d_b))
                    phys = (
                        diverging
                        & (np.abs(sl_p) >= max(min_slope_px_per_deg, 5.0))
                        & (np.abs(ic_p - x_mid) <= max_intercept_offset)
                    )
                    if np.any(phys):
                        sl_p, ic_p = sl_p[phys], ic_p[phys]
                        # Evaluate all candidate lines against every candidate frame in one matrix op.
                        resid_mat = np.abs(pos[None, :] - (ic_p[:, None] + sl_p[:, None] * t_all[None, :]))
                        inlier_mat = resid_mat <= reject_px
                        counts_in = inlier_mat.sum(axis=1)
                        enough = counts_in >= min_frames
                        if np.any(enough):
                            sl_p = sl_p[enough]
                            ic_p = ic_p[enough]
                            resid_mat = resid_mat[enough]
                            inlier_mat = inlier_mat[enough]
                            counts_in = counts_in[enough]

                            pos_hi = np.where(inlier_mat, pos[None, :], -np.inf).max(axis=1)
                            pos_lo = np.where(inlier_mat, pos[None, :], np.inf).min(axis=1)
                            t_hi = np.where(inlier_mat, t_all[None, :], -np.inf).max(axis=1)
                            t_lo = np.where(inlier_mat, t_all[None, :], np.inf).min(axis=1)
                            span_ok = ((pos_hi - pos_lo) >= max(min_span_px, 1e-9)) & ((t_hi - t_lo) > 0)
                            if np.any(span_ok):
                                sl_p = sl_p[span_ok]
                                ic_p = ic_p[span_ok]
                                resid_mat = resid_mat[span_ok]
                                inlier_mat = inlier_mat[span_ok]
                                counts_in = counts_in[span_ok]

                                inlier_mean_resid = np.where(inlier_mat, resid_mat, 0.0).sum(axis=1) / counts_in
                                best_candidates = np.lexsort((inlier_mean_resid, -counts_in))
                                packed_masks = np.packbits(inlier_mat, axis=1)
                                seen_masks: set[bytes] = set()
                                valid_checked = 0
                                refined_checked = 0
                                best_tuple: tuple[int, float, float, float, np.ndarray] | None = None
                                for idx_c in best_candidates:
                                    mask_key = packed_masks[idx_c].tobytes()
                                    if mask_key in seen_masks:
                                        continue
                                    seen_masks.add(mask_key)
                                    mask_c = inlier_mat[idx_c]
                                    if min_distinct_tth > 1 and np.unique(t_round[mask_c]).size < min_distinct_tth:
                                        continue
                                    if refined_checked >= 512:
                                        break
                                    refined_checked += 1
                                    sl_r, ic_r, kp_r = _refine_line(
                                        float(sl_p[idx_c]),
                                        float(ic_p[idx_c]),
                                        init_keep=mask_c,
                                    )
                                    n_in = int(kp_r.sum())
                                    if (
                                        n_in < min_frames
                                        or not np.isfinite(sl_r)
                                        or sl_r == 0
                                        or not np.isfinite(1.0 / abs(sl_r))
                                        or abs(sl_r) < min_slope_px_per_deg
                                    ):
                                        continue
                                    if np.ptp(t_all[kp_r]) <= 0 or float(np.ptp(pos[kp_r])) < max(min_span_px, 1e-9):
                                        continue
                                    if min_distinct_tth > 1 and np.unique(t_round[kp_r]).size < min_distinct_tth:
                                        continue
                                    t_ak = np.abs(t_all[kp_r])
                                    pr_k = ic_r + sl_r * t_all[kp_r]
                                    d0 = abs(float(pr_k[int(np.argmin(t_ak))]) - x_mid)
                                    d1 = abs(float(pr_k[int(np.argmax(t_ak))]) - x_mid)
                                    if d1 <= d0 + 2.0 or abs(ic_r - x_mid) > max_intercept_offset:
                                        continue
                                    rms_r = float(np.sqrt(np.mean((pos[kp_r] - pr_k) ** 2)))
                                    if max_rms_px is not None and rms_r > max_rms_px:
                                        continue
                                    valid_checked += 1
                                    cand_key = (n_in, -rms_r)
                                    if best_tuple is None or cand_key > (best_tuple[0], -best_tuple[1]):
                                        best_tuple = (n_in, rms_r, sl_r, ic_r, kp_r)
                                    if valid_checked >= 12:
                                        break
                                if best_tuple is not None:
                                    _, _, slope, intercept, keep = best_tuple
    if (
        keep.sum() < min_frames
        or not np.isfinite(slope)
        or slope == 0
        or np.ptp(pos[keep]) == 0
        or not np.isfinite(1.0 / abs(slope))
    ):
        raise CalibrationError(
            f"No transmitted-beam streak found ({int(keep.sum())} usable frames, {min_frames} needed). "
            "Enter °/pixel manually."
        )

    # Data-driven terminal active-detector cutoff detection.
    used_set = set(frames[keep].tolist())
    lo, hi = int(np.floor(min(exclude))), int(np.ceil(max(exclude)))
    n = min(counts.shape[0], tth.size)
    if written_arr is not None:
        n = min(n, written_arr.size)

    border_tol = max(reject_px, float(edge_margin))
    on_line_border = {
        k for k, j_pk in border_peaks.items()
        if abs((j_pk + 0.5) - (intercept + slope * tth[k])) <= border_tol
    }

    detected_edge_px: float | None = None
    trimmed_edge = 0
    if trim_internal_edge:
        probe_x_pred: list[float] = []
        for k in range(n):
            if written_arr is not None and not written_arr[k]:
                continue
            if not np.isfinite(tth[k]):
                continue
            angle = abs(tth[k])
            if angle < min_tth or (max_tth is not None and angle > max_tth):
                continue
            if k in used_set or k in on_line_border:
                continue
            xp = float(intercept + slope * tth[k])
            if (lo - half_width - 1) <= xp <= (hi + half_width + 1):
                continue
            probe_x_pred.append(xp)

        probe_x = np.asarray(probe_x_pred, dtype=float)
        x_hi = float(np.max(pos[keep]))
        x_lo = float(np.min(pos[keep]))
        upper_border = [border_peaks[k] + 0.5 for k in on_line_border if border_peaks[k] >= nx - edge_margin]
        lower_border = [border_peaks[k] + 0.5 for k in on_line_border if border_peaks[k] < edge_margin]
        x_hi_edge = max(x_hi, max(upper_border)) if upper_border else x_hi
        x_lo_edge = min(x_lo, min(lower_border)) if lower_border else x_lo

        has_upper_edge = int(np.sum((probe_x > x_hi_edge + 2.0) & (probe_x < nx - 1.0))) >= 2
        has_lower_edge = int(np.sum((probe_x > 1.0) & (probe_x < x_lo_edge - 2.0))) >= 2

        trimmed_mask = np.zeros(frames.size, dtype=bool)
        if has_upper_edge:
            detected_edge_px = x_hi_edge
            if edge_margin > 0:
                cand_trim = keep & (pos > x_hi_edge - edge_margin)
                remaining = keep & ~cand_trim
                if remaining.sum() >= min_frames and np.ptp(t_all[remaining]) > 0:
                    trimmed_mask |= cand_trim
        if has_lower_edge:
            if detected_edge_px is None or slope < 0:
                detected_edge_px = x_lo_edge
            if edge_margin > 0:
                cand_trim = keep & ~trimmed_mask & (pos < x_lo_edge + edge_margin)
                remaining = keep & ~(trimmed_mask | cand_trim)
                if remaining.sum() >= min_frames and np.ptp(t_all[remaining]) > 0:
                    trimmed_mask |= cand_trim

        trimmed_edge = int(trimmed_mask.sum())
        if trimmed_edge > 0:
            keep = keep & ~trimmed_mask
            if np.ptp(pos[keep]) == 0:
                raise CalibrationError(
                    f"No transmitted-beam streak found ({int(keep.sum())} usable frames after edge trim, "
                    f"{min_frames} needed). Enter °/pixel manually."
                )
            new_slope, new_intercept = np.polyfit(t_all[keep], pos[keep], 1)
            if not np.isfinite(new_slope) or new_slope == 0 or not np.isfinite(1.0 / abs(new_slope)):
                raise CalibrationError(
                    f"No transmitted-beam streak found ({int(keep.sum())} usable frames after edge trim, "
                    f"{min_frames} needed). Enter °/pixel manually."
                )
            slope, intercept = float(new_slope), float(new_intercept)

    used = frames[keep]
    tth_used = tth[used]
    pos_used = pos[keep]
    resid = pos_used - (intercept + slope * tth_used)
    rms_px = float(np.sqrt(np.mean(resid**2)))

    if min_distinct_tth > 1 and np.unique(np.round(tth_used, 4)).size < min_distinct_tth:
        raise CalibrationError(
            "No transmitted-beam streak found (insufficient distinct 2θ values). Enter °/pixel manually."
        )
    if min_span_px > 0 and float(np.ptp(pos_used)) < min_span_px:
        raise CalibrationError(
            "No transmitted-beam streak found (peak does not move across detector). Enter °/pixel manually."
        )
    if min_slope_px_per_deg > 0 and abs(slope) < min_slope_px_per_deg:
        raise CalibrationError(
            "No transmitted-beam streak found (fitted slope too shallow). Enter °/pixel manually."
        )
    if max_rms_px is not None and rms_px > max_rms_px:
        raise CalibrationError(
            f"No transmitted-beam streak found (fit RMS {rms_px:.2f} px exceeds limit). Enter °/pixel manually."
        )
    if require_away_from_specular:
        x_mid = 0.5 * (float(min(exclude)) + float(max(exclude)))
        t_abs = np.abs(tth_used)
        pos_pred = intercept + slope * tth_used
        d_min = abs(float(pos_pred[int(np.argmin(t_abs))]) - x_mid)
        d_max = abs(float(pos_pred[int(np.argmax(t_abs))]) - x_mid)
        if d_max <= d_min + 2.0 or abs(intercept - x_mid) > max(80.0, 0.25 * nx):
            raise CalibrationError(
                "No transmitted-beam streak found (candidate does not diverge from specular peak). "
                "Enter °/pixel manually."
            )

    return TransmittedBeamFit(
        float(slope),
        float(intercept),
        rms_px,
        used,
        pos_used,
        tth_used,
        min_tth_used=float(np.min(tth_used)),
        max_tth_used=float(np.max(tth_used)),
        excluded_low_tth=int(excluded_low_tth),
        excluded_edge=int(len(on_line_border) + trimmed_edge),
        detected_edge_px=detected_edge_px,
    )


def fit_transmitted_beam(
    counts: np.ndarray,
    tth: np.ndarray,
    exclude: tuple[float, float],
    *,
    min_frames: int = 5,
    reject_px: float = 3.0,
    min_tth: float = 0.40,
    max_tth: float | None = None,
    edge_margin: int = 20,
    written: np.ndarray | None = None,
) -> TransmittedBeamFit:
    """Robust straight-line fit of the transmitted-beam streak position against 2θ.

    Fits the unreflected **transmitted beam** recorded during a reflectometry
    scan (sample in the beam) — *not* a separate sample-out direct-beam scan.
    Below ``min_tth`` (default 0.40°), grazing-angle sample masking shifts the
    transmitted-beam centre toward the specular ridge (Gibaud, Vignaud & Sinha
    1993, *Acta Cryst.* A49, Eq. 13 & Fig. 4) and contaminates the specular ROI;
    those frames are excluded in the primary pass. Outliers (other scattering
    features winning the per-frame peak search) are removed iteratively at
    ``max(reject_px, 3 × robust σ)`` from the line.

    For robustness across detector orientations and analyzer setups:
    1. First fits across both sides of the specular band at ``min_tth``.
    2. If no moving transmitted-beam streak is found (for example when a static
       leakage feature on one side of specular masks the moving beam on the
       other side), searches strictly left (``x < exclude[0]``) and strictly
       right (``x >= exclude[1]``) of the specular band independently.
    3. When the default ``min_tth`` (0.40°) still yields no streak (for example
       supermirror-analyzer 4-channel scans whose angular acceptance cuts off
       the transmitted beam near 2θ ≈ 0.30° with lower counts), falls back to a
       strictly validated per-side search down to 2θ ≥ 0.16°.

    After the initial robust fit, valid measured frames whose predicted
    transmitted-beam position lies past the inlier streak yet inside the
    detector array are used to detect an internal active-detector cutoff (such
    as SuperADAM's cathode border around x ≈ 912 px inside a 1024 px readout).
    When detected, inliers within ``edge_margin`` pixels of that cutoff are
    excluded and the line is refitted on the clean interior.
    """
    min_tth, max_tth = _validate_tth_bounds(min_tth, max_tth)
    edge_margin = _validate_edge_margin(edge_margin)
    written_arr = _validate_written(written)
    half_width = 6
    counts_arr = np.asarray(counts, dtype=float)
    tth_arr = np.asarray(tth, dtype=float)

    # Tier 1: primary full-detector pass at caller's min_tth (preserves exact behavior on standard scans).
    primary_err: CalibrationError | None = None
    try:
        primary_fit = _fit_transmitted_beam_pass(
            counts_arr,
            tth_arr,
            exclude,
            min_frames=min_frames,
            reject_px=reject_px,
            min_tth=min_tth,
            max_tth=max_tth,
            min_counts=50.0,
            contrast=8.0,
            min_window_sum=0.0,
            half_width=half_width,
            edge_margin=edge_margin,
            written_arr=written_arr,
            side="both",
        )
        if float(np.ptp(primary_fit.positions_px)) >= 5.0 and abs(primary_fit.slope_px_per_deg) >= 5.0:
            return primary_fit
        primary_err = CalibrationError(
            "No transmitted-beam streak found (peak does not move across detector). Enter °/pixel manually."
        )
    except CalibrationError as exc:
        primary_err = exc

    # Tier 2: search left and right of specular independently at caller's min_tth so a static
    # feature on one side cannot drown out a moving transmitted beam on the opposite side.
    side_fits: list[TransmittedBeamFit] = []
    for side in ("left", "right"):
        try:
            fit = _fit_transmitted_beam_pass(
                counts_arr,
                tth_arr,
                exclude,
                min_frames=min_frames,
                reject_px=reject_px,
                min_tth=min_tth,
                max_tth=max_tth,
                min_counts=50.0,
                contrast=8.0,
                min_window_sum=0.0,
                half_width=half_width,
                edge_margin=edge_margin,
                written_arr=written_arr,
                side=side,
                require_away_from_specular=True,
                min_span_px=5.0,
                min_slope_px_per_deg=5.0,
            )
            side_fits.append(fit)
        except CalibrationError:
            pass

    if side_fits:
        side_fits.sort(key=lambda f: (-f.frames.size, f.rms_px))
        return side_fits[0]

    # Tier 3: low-2θ / analyzer-cutoff per-side fallback (e.g. 4-channel supermirror analyzer scans
    # where the transmitted beam sits on the opposite side with lower counts and cuts off near 2θ ≈ 0.30°).
    low_tth_floor = 0.16
    if min_tth <= 0.40 + 1e-9 and (max_tth is None or max_tth > low_tth_floor):
        fallback_min_tth = min(min_tth, low_tth_floor)
        fallback_fits: list[TransmittedBeamFit] = []
        for side in ("left", "right"):
            try:
                fit = _fit_transmitted_beam_pass(
                    counts_arr,
                    tth_arr,
                    exclude,
                    min_frames=min_frames,
                    reject_px=reject_px,
                    min_tth=fallback_min_tth,
                    max_tth=max_tth,
                    min_counts=3.0,
                    contrast=3.0,
                    min_window_sum=10.0,
                    half_width=half_width,
                    edge_margin=edge_margin,
                    written_arr=written_arr,
                    side=side,
                    trim_internal_edge=False,
                    require_away_from_specular=True,
                    min_span_px=6.0,
                    min_slope_px_per_deg=20.0,
                    max_rms_px=1.5,
                    min_distinct_tth=3,
                )
                fallback_fits.append(fit)
            except CalibrationError:
                pass
        if fallback_fits:
            fallback_fits.sort(key=lambda f: (-f.frames.size, f.rms_px))
            return fallback_fits[0]

    raise primary_err or CalibrationError(
        f"No transmitted-beam streak found (0 usable frames, {min_frames} needed). "
        "Enter °/pixel manually."
    )


# Backward-compatible aliases for older callers/tests referencing the former names.
find_direct_beam = find_transmitted_beam
fit_direct_beam = fit_transmitted_beam


def specular_center(
    counts: np.ndarray,
    x_ranges: np.ndarray,
    *,
    min_counts: float = 200.0,
    tth: np.ndarray | None = None,
    min_tth: float = 0.40,
    written: np.ndarray | None = None,
) -> float:
    """Median over frames of the intensity centroid inside each frame's ROI X range.

    When ``tth`` is provided, prefers frames with ``|2θ| >= min_tth`` (default
    0.40°) so low-angle transmitted-beam overlap inside the specular ROI cannot
    bias ``x₀`` (Gibaud, Vignaud & Sinha 1993, *Acta Cryst.* A49, Eq. 13 & Fig. 4).
    Falls back to all valid measured frames only if no frame with ``|2θ| >=
    min_tth`` meets ``min_counts``. Unwritten frames (``written[i] == False``)
    are always skipped.
    """
    min_tth, _ = _validate_tth_bounds(min_tth)
    written_arr = _validate_written(written)
    counts = np.asarray(counts, dtype=float)
    ranges = np.asarray(x_ranges, dtype=float)
    tth_arr = None if tth is None else np.asarray(tth, dtype=float)
    n = min(counts.shape[0], ranges.shape[0])
    if written_arr is not None:
        n = min(n, written_arr.size)

    high_tth_centres: list[float] = []
    all_centres: list[float] = []
    for i in range(n):
        if written_arr is not None and not written_arr[i]:
            continue
        a, b = ranges[i]
        lo, hi = int(round(min(a, b))), int(round(max(a, b)))
        lo, hi = max(lo, 0), min(hi, counts.shape[1])
        if hi <= lo:
            continue
        w = np.clip(np.nan_to_num(counts[i, lo:hi], nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
        total = float(w.sum())
        if total > 0 and total >= min_counts:
            # Pixel i spans [i, i + 1): centroid in the same edge coordinates as α_f.
            centre = float(np.sum((np.arange(lo, hi) + 0.5) * w) / total)
            all_centres.append(centre)
            if tth_arr is not None and i < tth_arr.size and np.isfinite(tth_arr[i]) and abs(tth_arr[i]) >= min_tth:
                high_tth_centres.append(centre)
    centres = high_tth_centres if (tth_arr is not None and high_tth_centres) else all_centres
    if not centres:
        raise CalibrationError("No frame has enough specular counts in the ROI to locate x₀.")
    return float(np.median(centres))


def calibrate(
    counts: np.ndarray,
    tth: np.ndarray,
    roi_x_ranges: np.ndarray,
    *,
    guard_px: float = 15.0,
    y_rows: tuple[int, int] | None = None,
    min_tth: float = 0.40,
    max_tth: float | None = None,
    edge_margin: int = 20,
    written: np.ndarray | None = None,
) -> AngleCalibration:
    """Transmitted-beam °/pixel and direction, with x₀ from the specular peak.

    Applies low-2θ exclusion (``min_tth``, default 0.40°; Gibaud, Vignaud &
    Sinha 1993, *Acta Cryst.* A49, Eq. 13 & Fig. 4) to both the specular centre
    and transmitted-beam fit, optional upper ``max_tth`` cutoff, active-detector-
    edge exclusion (``edge_margin`` px), and unwritten-frame skipping
    (``written``).
    """
    _validate_tth_bounds(min_tth, max_tth)
    _validate_edge_margin(edge_margin)
    written_arr = _validate_written(written)
    x0 = specular_center(counts, roi_x_ranges, tth=tth, min_tth=min_tth, written=written_arr)
    fit = fit_transmitted_beam(
        counts,
        tth,
        (x0 - guard_px, x0 + guard_px),
        min_tth=min_tth,
        max_tth=max_tth,
        edge_margin=edge_margin,
        written=written_arr,
    )
    return AngleCalibration(
        fit.deg_per_pixel,
        x0,
        fit.sign,
        fit,
        fit_y_rows=None if y_rows is None else (int(y_rows[0]), int(y_rows[1])),
    )


def alpha_f_offset_for_pixel(
    x,
    nx: int,
    calibration: AngleCalibration,
) -> np.ndarray | float:
    """Exit-angle offset ``α_f − (2θ − θ)`` (deg) at edge-based pixel coordinate(s) ``x``.

    Pixel ``i`` spans ``[i, i + 1)`` with centre ``i + 0.5``.

    * ``transmitted_beam`` mode: ``sign * (x - x0) * deg_per_pixel``
    * ``pysared`` mode: ``sign * degrees(arctan((x - x0) * (detector_width_mm / nx) / sample_detector_distance_mm))``
    """
    n = _validate_nx(nx)
    scalar = np.ndim(x) == 0
    x_arr = np.asarray(x, dtype=float)
    if calibration.mode == "pysared":
        mm_per_pix = calibration.detector_width_mm / n
        out = calibration.sign * np.degrees(
            np.arctan((x_arr - calibration.x0) * mm_per_pix / calibration.sample_detector_distance_mm)
        )
    else:
        out = calibration.sign * (x_arr - calibration.x0) * calibration.deg_per_pixel
    return float(out) if scalar else np.asarray(out, dtype=float)


def alpha_f_offsets(nx: int, calibration: AngleCalibration, *, edges: bool = False) -> np.ndarray:
    """α_f − (2θ − θ) for pixel centres (default) or the nx + 1 pixel edges."""
    n = _validate_nx(nx)
    x = np.arange(n + 1, dtype=float) if edges else np.arange(n, dtype=float) + 0.5
    return np.asarray(alpha_f_offset_for_pixel(x, n, calibration), dtype=float)


def pixel_for_alpha_f_offset(
    offset_deg,
    nx: int,
    calibration: AngleCalibration,
) -> np.ndarray | float:
    """Exact inverse of :func:`alpha_f_offset_for_pixel`: pixel coordinate ``x`` for ``α_f − (2θ − θ)``.

    Returns edge-based pixel coordinate(s) ``x`` (pixel index is ``int(np.floor(x))``
    when ``0 <= x < nx``):

    * ``transmitted_beam`` mode: ``x0 + sign * offset_deg / deg_per_pixel``
    * ``pysared`` mode: ``x0 + sign * (L / (detector_width_mm / nx)) * tan(radians(offset_deg))``
      for ``|offset_deg| < 90°``; offsets with ``|offset_deg| >= 90°`` have no
      preimage on a flat detector and return ``NaN``.
    """
    n = _validate_nx(nx)
    scalar = np.ndim(offset_deg) == 0
    off = np.asarray(offset_deg, dtype=float)
    if calibration.mode == "pysared":
        mm_per_pix = calibration.detector_width_mm / n
        valid = np.isfinite(off) & (np.abs(off) < 90.0)
        safe_off = np.where(valid, off, 0.0)
        out = np.where(
            valid,
            calibration.x0
            + calibration.sign
            * (calibration.sample_detector_distance_mm / mm_per_pix)
            * np.tan(np.radians(safe_off)),
            np.nan,
        )
    else:
        out = calibration.x0 + calibration.sign * off / calibration.deg_per_pixel
    return float(out) if scalar else np.asarray(out, dtype=float)


def alpha_angles(th, tth, nx: int, calibration: AngleCalibration):
    """(α_i per frame, α_f per frame and pixel centre) for the given frames."""
    th = np.asarray(th, dtype=float)
    tth = np.asarray(tth, dtype=float)
    alpha_f = (tth - th)[:, None] + alpha_f_offsets(nx, calibration)[None, :]
    return th.copy(), alpha_f


def alpha_i_strip_edges(alpha_i: np.ndarray) -> np.ndarray:
    """(n, 2) display extent of each frame's α_i strip.

    Each frame is measured at one θ; its strip spans halfway to the nearest
    distinct neighbouring θ on each side (display width only, no interpolation
    of counts). A single frame, or repeated θ, gets the typical step.
    """
    a = np.asarray(alpha_i, dtype=float)
    if a.size == 0:
        return np.zeros((0, 2))
    distinct = np.unique(a[np.isfinite(a)])
    steps = np.diff(distinct)
    default = float(np.median(steps)) if steps.size else 0.01
    out = np.empty((a.size, 2))
    for k, v in enumerate(a):
        below = distinct[distinct < v]
        above = distinct[distinct > v]
        lo = (v - below[-1]) / 2 if below.size else default / 2
        hi = (above[0] - v) / 2 if above.size else default / 2
        out[k] = (v - lo, v + hi)
    return out


__all__ = [
    "AngleCalibration",
    "CalibrationError",
    "DETECTOR_WIDTH_MM",
    "DirectBeamFit",
    "PYSARED_DEFAULT_DISTANCE_MM",
    "TransmittedBeamFit",
    "alpha_angles",
    "alpha_f_offset_for_pixel",
    "alpha_f_offsets",
    "alpha_i_strip_edges",
    "calibrate",
    "effective_deg_per_pixel",
    "find_direct_beam",
    "find_transmitted_beam",
    "fit_direct_beam",
    "fit_transmitted_beam",
    "implied_distance_mm",
    "pixel_for_alpha_f_offset",
    "pixel_pitch_mm",
    "specular_center",
]
