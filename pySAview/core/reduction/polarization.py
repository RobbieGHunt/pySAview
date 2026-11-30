"""Polarized neutron spin-state selection, pairing, pooling, and asymmetry.

Follows the SuperADAM flipper convention:
- ``Flipper1 == 0``: flipper ON -> spin-down ``d`` (2-ch pySAred ``dd``)
- ``Flipper1 == 1``: flipper OFF -> spin-up ``u`` (2-ch pySAred ``uu``)

For 4-channel measurements with the polarization analyzer (``Flipper2`` active
with both ``0`` and ``1`` states):
- ``(Flipper1 == 1, Flipper2 == 1)`` -> ``uu`` (OFF/OFF)
- ``(Flipper1 == 1, Flipper2 == 0)`` -> ``ud`` (OFF/ON)
- ``(Flipper1 == 0, Flipper2 == 0)`` -> ``dd`` (ON/ON)
- ``(Flipper1 == 0, Flipper2 == 1)`` -> ``du`` (ON/OFF)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re

import numpy as np

from pySAview.core.reduction.normalization import (
    NORMALIZATION_UNITS,
    NormalizedMap,
    normalize_map,
)

CANONICAL_POLARIZATION_ORDER: tuple[str, ...] = ("uu", "ud", "dd", "du")

POLARIZATION_ALIASES: dict[str, str] = {
    "u": "uu",
    "uu": "uu",
    "up": "uu",
    "spin_up": "uu",
    "spin-up": "uu",
    "spin up": "uu",
    "i+": "uu",
    "iplus": "uu",
    "r++": "uu",
    "++": "uu",
    "d": "dd",
    "dd": "dd",
    "down": "dd",
    "spin_down": "dd",
    "spin-down": "dd",
    "spin down": "dd",
    "i-": "dd",
    "iminus": "dd",
    "r--": "dd",
    "--": "dd",
    "ud": "ud",
    "up_down": "ud",
    "up-down": "ud",
    "r+-": "ud",
    "+-": "ud",
    "du": "du",
    "down_up": "du",
    "down-up": "du",
    "r-+": "du",
    "-+": "du",
}


def canonical_pol_tag(spin: str | None, label: str = "") -> str | None:
    """Map a spin key or curve label to a canonical pySAred polarization tag (``uu``, ``dd``, ``ud``, ``du``)."""
    if spin is not None:
        key = str(spin).strip().lower()
        if key in POLARIZATION_ALIASES:
            return POLARIZATION_ALIASES[key]
    if label:
        text = str(label).strip()
        # Strip leading dataset prefix like "[#5572] "
        if text.startswith("[") and "]" in text:
            text = text.split("]", 1)[1].strip()
        low = text.lower()
        if low in POLARIZATION_ALIASES:
            return POLARIZATION_ALIASES[low]
        head = re.split(r"[\s(\[]+", low, maxsplit=1)[0]
        if head in POLARIZATION_ALIASES:
            return POLARIZATION_ALIASES[head]
    return None


def spin_style_family(spin: str | None) -> str | None:
    """Map any 2- or 4-channel spin key to its Chart Display style control key (``u``, ``d``, ``ud``, ``du``)."""
    if spin is None:
        return None
    tag = canonical_pol_tag(spin)
    if tag == "uu":
        return "u"
    if tag == "dd":
        return "d"
    if tag in ("ud", "du"):
        return tag
    return None


def has_four_channel_flippers(
    flipper1: np.ndarray | None,
    flipper2: np.ndarray | None,
) -> bool:
    """True when both Flipper1 and Flipper2 are present with matching lengths and both take 0 and 1."""
    if flipper1 is None or flipper2 is None:
        return False
    f1 = np.asarray(flipper1, dtype=float)
    f2 = np.asarray(flipper2, dtype=float)
    if f1.ndim != 1 or f2.ndim != 1 or f1.size != f2.size or f1.size == 0:
        return False
    return bool(np.any(f1 == 0) and np.any(f1 == 1) and np.any(f2 == 0) and np.any(f2 == 1))


def select_reduced_channels(
    channels: Sequence[str | None],
    spin_mode: str,
) -> list[str | None]:
    """Filter available reduced-scan channel keys according to the selected ``spin_mode``."""
    available = list(channels)
    if not available:
        return []
    if spin_mode in ("split", "all"):
        return available

    wanted_map: dict[str, tuple[str, ...]] = {
        "flipper1": ("uu",),
        "uu": ("uu",),
        "flipper0": ("dd",),
        "dd": ("dd",),
        "ud": ("ud",),
        "du": ("du",),
        "nsf": ("uu", "dd"),
        "sf": ("ud", "du"),
    }
    wanted = wanted_map.get(spin_mode)
    if wanted is None:
        return available
    return [ch for ch in available if canonical_pol_tag(ch) in wanted]


def select_frames(n_frames: int, flipper: np.ndarray | None, spin: str) -> np.ndarray:
    """Frame indices for 'all', 'up' (Flipper1 == 1, OFF) or 'down' (Flipper1 == 0, ON)."""
    every = np.arange(n_frames)
    if spin == "all" or flipper is None:
        return every
    state = np.asarray(flipper, dtype=float)[:n_frames]
    wanted = 1.0 if spin == "up" else 0.0
    return np.flatnonzero(state == wanted)


def split_indices_by_flipper(
    x_data: np.ndarray,
    flipper_data: np.ndarray,
    spin_mode: str = "split",
    *,
    flipper2_data: np.ndarray | None = None,
) -> list[tuple[str | None, str, np.ndarray]]:
    """Split scan point indices by flipper state(s) without UI or color dependencies.

    Parameters
    ----------
    x_data:
        1D array of independent-axis coordinates used to sort split spin channels.
    flipper_data:
        1D array of Flipper1 state values (``0`` = ``d (ON)``, ``1`` = ``u (OFF)``).
    spin_mode:
        - ``'all'``: single group ``(None, 'All states', unsorted_indices)``
        - ``'split'``: all present spin channels, each sorted by ``x_data``
        - ``'flipper0'`` / ``'dd'``: only ``d`` / ``dd``
        - ``'flipper1'`` / ``'uu'``: only ``u`` / ``uu``
        - ``'ud'`` / ``'du'``: only the requested 4-channel spin-flip state
        - ``'nsf'``: non-spin-flip channels (``d``/``u`` or ``uu``/``dd``)
        - ``'sf'``: spin-flip channels (``ud``/``du``; empty for 2-channel data)
    flipper2_data:
        Optional 1D array of Flipper2 (analyzer flipper) state values. When both
        ``Flipper1`` and ``Flipper2`` vary over ``{0, 1}``, splits into 4-channel
        PNR states ``uu``, ``ud``, ``dd``, ``du``.

    Returns
    -------
    list[tuple[str | None, str, np.ndarray]]
        Each entry is ``(spin_key, label, indices)``.
    """
    x = np.asarray(x_data)
    indices = np.arange(len(x))
    if spin_mode == "all":
        return [(None, "All states", indices)]

    f1 = np.asarray(flipper_data)
    if has_four_channel_flippers(f1, flipper2_data):
        f2 = np.asarray(flipper2_data)
        state_specs = (
            ("uu", "uu (OFF/OFF)", (f1 == 1) & (f2 == 1)),
            ("ud", "ud (OFF/ON)", (f1 == 1) & (f2 == 0)),
            ("dd", "dd (ON/ON)", (f1 == 0) & (f2 == 0)),
            ("du", "du (ON/OFF)", (f1 == 0) & (f2 == 1)),
        )
        allowed_map: dict[str, set[str]] = {
            "split": {"uu", "ud", "dd", "du"},
            "flipper1": {"uu"},
            "uu": {"uu"},
            "flipper0": {"dd"},
            "dd": {"dd"},
            "ud": {"ud"},
            "du": {"du"},
            "nsf": {"uu", "dd"},
            "sf": {"ud", "du"},
        }
        allowed = allowed_map.get(spin_mode, {"uu", "ud", "dd", "du"})
        groups: list[tuple[str | None, str, np.ndarray]] = []
        for spin_key, label, mask in state_specs:
            if spin_key in allowed and np.any(mask):
                idx = indices[mask]
                groups.append((spin_key, label, idx[np.argsort(x[mask])]))
        return groups

    mask0 = f1 == 0
    mask1 = f1 == 1

    groups = []
    if spin_mode in ("split", "flipper0", "dd", "nsf") and np.any(mask0):
        idx0 = indices[mask0]
        sorted_idx0 = idx0[np.argsort(x[mask0])]
        groups.append(("d", "d (ON)", sorted_idx0))

    if spin_mode in ("split", "flipper1", "uu", "nsf") and np.any(mask1):
        idx1 = indices[mask1]
        sorted_idx1 = idx1[np.argsort(x[mask1])]
        groups.append(("u", "u (OFF)", sorted_idx1))

    if not groups:
        if spin_mode in ("flipper0", "flipper1", "dd", "uu", "ud", "du", "sf", "nsf"):
            return []
        return [(None, "Scan", indices)]

    return groups


def pair_spin_frames(th, tth, flipper, written=None, tol_deg: float = 2e-3):
    """Pair each spin-up frame (Flipper1 = 1, OFF) with an unused spin-down frame (0, ON) at the same θ and 2θ.

    The nearest-in-sequence down frame within ``tol_deg`` in both angles is
    used; unwritten frames are never paired. Returns (up, down) index arrays.
    """
    th = np.asarray(th, dtype=float)
    tth = np.asarray(tth, dtype=float)
    flipper = np.asarray(flipper, dtype=float)
    n = min(th.size, tth.size, flipper.size)
    usable = np.isfinite(th[:n]) & np.isfinite(tth[:n])
    if written is not None:
        usable &= np.asarray(written, dtype=bool)[:n]
    ups = np.flatnonzero(usable & (flipper[:n] == 1))
    downs = np.flatnonzero(usable & (flipper[:n] == 0))
    taken = np.zeros(downs.size, dtype=bool)
    pairs = []
    for u in ups:
        match = (~taken & (np.abs(th[downs] - th[u]) <= tol_deg) & (np.abs(tth[downs] - tth[u]) <= tol_deg))
        if not np.any(match):
            continue
        candidates = np.flatnonzero(match)
        k = candidates[np.argmin(np.abs(downs[candidates] - u))]
        taken[k] = True
        pairs.append((u, downs[k]))
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1]


@dataclass
class SummedSpinMap(NormalizedMap):
    """Pooled u + d spin channels: ``frame_indices`` are the up frames, ``partner_indices`` the down frames."""

    partner_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


def sum_spin_frames(counts, up, down, mode: str = "raw", *, exposure=None, monitor=None,
                    monitor_variance=None) -> SummedSpinMap:
    """Per-pixel pooled intensity of paired spin-up and spin-down frames.

    raw:     N_u + N_d,                   var = N_u + N_d
    time:    (N_u + N_d) / (t_u + t_d),   var = (N_u + N_d) / (t_u + t_d)**2
    monitor: (N_u + N_d) / (M_u + M_d),   var = N_tot / M_tot**2 + N_tot**2 * v_M / M_tot**4
             where N_tot = N_u + N_d, M_tot = M_u + M_d, and v_M = M_tot (or v_Mu + v_Md).

    Pairs where either frame has a missing, zero, negative or nonfinite
    denominator (or invalid monitor variance) become NaN and are reported in
    ``warnings``; nothing is clipped or substituted.
    """
    if mode not in NORMALIZATION_UNITS:
        raise ValueError(f"Unknown normalization mode: {mode}")
    up = np.asarray(up, dtype=int)
    down = np.asarray(down, dtype=int)
    if up.shape != down.shape:
        raise ValueError("Paired spin index arrays must have matching length")
    raw = np.asarray(counts, dtype=float)
    n_tot = raw[up] + raw[down]
    warnings: list[str] = []
    variance = n_tot.copy()

    if mode == "raw":
        values = n_tot.copy()
    else:
        source = exposure if mode == "time" else monitor
        name = "exposure time" if mode == "time" else "Monitor1"
        if source is None:
            raise ValueError(f"{name} is required for {mode} normalization")
        source = np.asarray(source, dtype=float)
        max_idx = max(int(up.max()), int(down.max())) + 1 if up.size else 0
        if source.shape[0] < max_idx:
            raise ValueError(f"{name} has fewer points than the detector has frames")
        su, sd = source[up], source[down]
        valid = np.isfinite(su) & (su > 0) & np.isfinite(sd) & (sd > 0)
        safe = np.where(valid, su + sd, np.nan)[:, None]
        if mode == "time":
            values = n_tot / safe
            variance = n_tot / safe**2
        else:
            v_m = safe
            if monitor_variance is not None:
                mv = np.asarray(monitor_variance, dtype=float)
                if mv.shape[0] < max_idx:
                    raise ValueError("Monitor1 variance has fewer points than the detector has frames")
                v_mu, v_md = mv[up], mv[down]
                bad_var = ~(np.isfinite(v_mu) & (v_mu >= 0) & np.isfinite(v_md) & (v_md >= 0))
                valid = valid & ~bad_var
                safe = np.where(valid, su + sd, np.nan)[:, None]
                v_m = np.where(valid, v_mu + v_md, np.nan)[:, None]
            values = np.where(valid[:, None], n_tot / safe, np.nan)
            variance = n_tot / safe**2 + n_tot**2 * v_m / safe**4
        bad_rows = int(np.count_nonzero(~valid))
        if bad_rows:
            warnings.append(f"{bad_rows} point(s) excluded: invalid {name} or its variance.")

    return SummedSpinMap(
        frame_indices=up,
        values=values,
        standard_uncertainty=np.sqrt(variance),
        mode=mode,
        units=NORMALIZATION_UNITS[mode],
        warnings=warnings,
        partner_indices=down,
    )


@dataclass
class AsymmetryMap(NormalizedMap):
    """Spin asymmetry rows: ``frame_indices`` are the up frames, ``partner_indices`` the down frames."""

    partner_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    low_count_mask: np.ndarray | None = None  # True where raw N_u + N_d is below the display threshold
    min_counts: float = 0.0
    up_values: np.ndarray | None = None
    down_values: np.ndarray | None = None


def spin_asymmetry(counts, up, down, mode: str = "raw", *, exposure=None, monitor=None,
                   monitor_variance=None, min_counts: float = 0.0) -> AsymmetryMap:
    """Per-pixel spin asymmetry SA = (I_u − I_d) / (I_u + I_d) of paired frames.

    I_u and I_d are the selected normalization of each frame (raw, per second or
    per monitor, as in ``normalize_map``), so unequal exposures cancel when a
    normalization is chosen. First-order 1σ uncertainty for independent u/d:

        var(SA) = (2 I_d / S²)² var(I_u) + (2 I_u / S²)² var(I_d),  S = I_u + I_d

    Pixels with S ≤ 0 or invalid normalization are NaN. ``low_count_mask``
    flags pixels with fewer than ``min_counts`` raw counts in u + d; it is for
    display only and does not change the values.
    """
    up = np.asarray(up, dtype=int)
    down = np.asarray(down, dtype=int)
    kw = dict(exposure=exposure, monitor=monitor, monitor_variance=monitor_variance)
    iu = normalize_map(counts, up, mode, **kw)
    idn = normalize_map(counts, down, mode, **kw)
    s = iu.values + idn.values
    valid = np.isfinite(s) & (s > 0)
    safe = np.where(valid, s, np.nan)
    sa = (iu.values - idn.values) / safe
    var = ((2 * idn.values / safe**2) ** 2 * iu.standard_uncertainty**2
           + (2 * iu.values / safe**2) ** 2 * idn.standard_uncertainty**2)
    raw = np.asarray(counts, dtype=float)
    low = (raw[up] + raw[down]) < min_counts
    warnings = list(dict.fromkeys(iu.warnings + idn.warnings))
    return AsymmetryMap(frame_indices=up, values=sa, standard_uncertainty=np.sqrt(var), mode=mode,
                        units="spin asymmetry (u−d)/(u+d)", warnings=warnings,
                        partner_indices=down, low_count_mask=low, min_counts=float(min_counts),
                        up_values=iu.values, down_values=idn.values)


__all__ = [
    "AsymmetryMap",
    "CANONICAL_POLARIZATION_ORDER",
    "POLARIZATION_ALIASES",
    "SummedSpinMap",
    "canonical_pol_tag",
    "has_four_channel_flippers",
    "pair_spin_frames",
    "select_frames",
    "select_reduced_channels",
    "spin_asymmetry",
    "spin_style_family",
    "split_indices_by_flipper",
    "sum_spin_frames",
]
