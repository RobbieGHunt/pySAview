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
    """Map any 2-channel, 4-channel, or unpolarized spin key to its Chart Display style key.

    Returns ``'u'``, ``'d'``, ``'ud'``, ``'du'``, or ``'nr'`` (for ``None`` / unpolarized / combined).
    """
    if spin is None:
        return "nr"
    low = str(spin).strip().lower()
    if low in ("nr", "unpolarized", "all", ""):
        return "nr"
    tag = canonical_pol_tag(spin)
    if tag == "uu":
        return "u"
    if tag == "dd":
        return "d"
    if tag in ("ud", "du"):
        return tag
    return "nr"


def _written_mask(n: int, written: np.ndarray | None) -> np.ndarray | None:
    if written is None:
        return None
    w = np.asarray(written, dtype=bool)
    if w.ndim != 1 or w.size < n:
        return None
    w_n = w[:n]
    return w_n if np.any(w_n) else None


def has_two_channel_flipper(
    flipper1: np.ndarray | None,
    written: np.ndarray | None = None,
) -> bool:
    """True when ``Flipper1`` is present and switches between both ``0`` and ``1`` on usable frames."""
    if flipper1 is None:
        return False
    f1 = np.asarray(flipper1, dtype=float)
    if f1.ndim != 1 or f1.size == 0:
        return False
    w = _written_mask(f1.size, written)
    if w is not None:
        f1 = f1[w]
    return bool(np.any(f1 == 0) and np.any(f1 == 1))


def has_four_channel_flippers(
    flipper1: np.ndarray | None,
    flipper2: np.ndarray | None,
    written: np.ndarray | None = None,
) -> bool:
    """True when both Flipper1 and Flipper2 are present with matching lengths and both take 0 and 1."""
    if flipper1 is None or flipper2 is None:
        return False
    f1 = np.asarray(flipper1, dtype=float)
    f2 = np.asarray(flipper2, dtype=float)
    if f1.ndim != 1 or f2.ndim != 1 or f1.size != f2.size or f1.size == 0:
        return False
    w = _written_mask(f1.size, written)
    if w is not None:
        f1 = f1[w]
        f2 = f2[w]
    return bool(np.any(f1 == 0) and np.any(f1 == 1) and np.any(f2 == 0) and np.any(f2 == 1))


def detect_scan_polarization_mode(scan) -> str:
    """Classify a ``ScanData`` as ``'4ch'``, ``'2ch'``, or ``'nr'`` (unpolarized / single-channel).

    On SuperADAM NeXus files, Nomad logs constant ``Flipper1 = 0`` / ``Flipper2 = 0``
    even during pure unpolarized NR scans (when ``count_repeater`` is off and the
    polarizer is translated out of the beam). Checking whether ``Flipper1`` /
    ``Flipper2`` actually switch over ``{0, 1}`` across written frames cleanly
    distinguishes pure NR from 2-channel and 4-channel PNR.
    """
    if scan is None:
        return "nr"
    if getattr(scan, "is_reduced", False) and getattr(scan, "reduced_info", None) is not None:
        tags = {
            canonical_pol_tag(ch.channel)
            for ch in scan.reduced_info.channels.values()
            if ch.channel is not None
        }
        if tags & {"ud", "du"}:
            return "4ch"
        if tags & {"uu", "dd"}:
            return "2ch"
        return "nr"

    variables = getattr(scan, "variables", None) or {}
    f1_var = variables.get("Flipper1")
    f2_var = variables.get("Flipper2")
    written = getattr(scan, "written_frames", None)
    f1 = None if f1_var is None else np.asarray(f1_var.data, dtype=float)
    f2 = None if f2_var is None else np.asarray(f2_var.data, dtype=float)
    if has_four_channel_flippers(f1, f2, written=written):
        return "4ch"
    if has_two_channel_flipper(f1, written=written):
        return "2ch"
    return "nr"


def _finite_motor_float(motor) -> float | None:
    if motor is None or motor.value is None:
        return None
    try:
        val = float(motor.value)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def describe_scan_polarization(scan) -> str:
    """Return a concise human-readable polarization summary including polarizer/analyzer motor hints."""
    mode = detect_scan_polarization_mode(scan)
    motors = getattr(scan, "motors", None) or {}
    hints: list[str] = []
    pol_val = _finite_motor_float(motors.get("pol_tr"))
    if pol_val is not None:
        hints.append(f"pol_tr={pol_val:.4g} mm")
    ana_val = _finite_motor_float(motors.get("ana_tr"))
    if ana_val is not None:
        hints.append(f"ana_tr={ana_val:.4g} mm")
    hint_str = f" ({', '.join(hints)})" if hints else ""
    if mode == "4ch":
        return f"4-channel PNR (uu, ud, dd, du){hint_str}"
    if mode == "2ch":
        return f"2-channel PNR (u, d){hint_str}"
    return f"Unpolarized / NR — no flipper switching{hint_str}"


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


def select_frames(
    n_frames: int,
    flipper: np.ndarray | None,
    mode: str,
    written: np.ndarray | None = None,
    *,
    flipper2: np.ndarray | None = None,
) -> np.ndarray:
    """Select frame indices by spin state (2-channel or 4-channel) and optional written mask.

    Supported ``mode`` values:
    - ``'all'``: all usable frames
    - 2-channel (``flipper2=None`` or inactive): ``'up'``/``'uu'`` (``Flipper1 == 1``),
      ``'down'``/``'dd'`` (``Flipper1 == 0``); ``'ud'``/``'du'`` return empty
    - 4-channel (``has_four_channel_flippers(flipper, flipper2)`` is True):
      ``'uu'``/``'up'`` ``(1, 1)``, ``'ud'`` ``(1, 0)``, ``'dd'``/``'down'`` ``(0, 0)``,
      ``'du'`` ``(0, 1)``
    """
    n_tot = max(0, int(n_frames))
    if n_tot == 0:
        return np.zeros(0, dtype=int)
    if written is not None:
        w = np.asarray(written, dtype=bool)
        nw = min(n_tot, w.size)
        usable = np.zeros(n_tot, dtype=bool)
        usable[:nw] = w[:nw]
    else:
        usable = np.ones(n_tot, dtype=bool)

    key = str(mode).strip().lower()
    if key == "all" or flipper is None:
        return np.flatnonzero(usable)

    f1 = np.asarray(flipper, dtype=float)[:n_tot]
    n = f1.size
    u = usable[:n]

    f2_slice: np.ndarray | None = None
    if flipper2 is not None:
        f2_arr = np.asarray(flipper2, dtype=float)[:n]
        if f2_arr.size == n and has_four_channel_flippers(f1, f2_arr, written=u):
            f2_slice = f2_arr

    if f2_slice is not None:
        if key in ("uu", "up"):
            mask = u & (f1 == 1.0) & (f2_slice == 1.0)
        elif key == "ud":
            mask = u & (f1 == 1.0) & (f2_slice == 0.0)
        elif key in ("dd", "down"):
            mask = u & (f1 == 0.0) & (f2_slice == 0.0)
        elif key == "du":
            mask = u & (f1 == 0.0) & (f2_slice == 1.0)
        else:
            raise ValueError(f"Unknown spin selection mode: {mode!r}")
        return np.flatnonzero(mask)

    if key in ("ud", "du"):
        return np.zeros(0, dtype=int)
    if key in ("up", "uu"):
        return np.flatnonzero(u & (f1 == 1.0))
    if key in ("down", "dd"):
        return np.flatnonzero(u & (f1 == 0.0))
    raise ValueError(f"Unknown spin selection mode: {mode!r}")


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

    # When Flipper1 never switches (e.g. pure unpolarized NR where Nomad logs constant 0 or 1),
    # default 'split' mode treats the scan as unpolarized NR rather than a fake d (ON) / u (OFF) spin channel.
    # Explicit polarized filters ('flipper0', 'flipper1', 'dd', 'uu', 'nsf') still honour the raw state.
    if spin_mode == "split" and not (np.any(mask0) and np.any(mask1)):
        if np.any(mask0 | mask1):
            valid_idx = indices[mask0 | mask1]
            return [(None, "NR (unpolarized)", valid_idx[np.argsort(x[valid_idx])])]
        return [(None, "Scan", indices)]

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


def pair_spin_frames(
    th,
    tth,
    flipper,
    written=None,
    tol_deg: float = 2e-3,
    *,
    flipper2=None,
    pair: str = "nsf",
):
    """Pair opposing spin-channel frames at matching θ and 2θ within ``tol_deg``.

    - On 2-channel scans (``flipper2=None`` or inactive):
      - ``pair="nsf"`` (default): pairs spin-up (``Flipper1 == 1``) with spin-down (``Flipper1 == 0``).
      - ``pair="sf"``: returns empty index arrays.
    - On 4-channel scans (``has_four_channel_flippers(flipper, flipper2)`` is True):
      - ``pair="nsf"``: pairs ``uu`` ``(1, 1)`` with ``dd`` ``(0, 0)`` ONLY (never mixes with ``ud``/``du``).
      - ``pair="sf"``: pairs ``ud`` ``(1, 0)`` with ``du`` ``(0, 1)`` ONLY.

    The nearest-in-sequence partner frame within ``tol_deg`` in both angles is
    used; unwritten frames are never paired. Returns ``(first, second)`` index arrays.
    """
    pair_key = str(pair).strip().lower()
    if pair_key not in ("nsf", "sf"):
        raise ValueError(f"Unknown spin pair mode: {pair!r}")

    th = np.asarray(th, dtype=float)
    tth = np.asarray(tth, dtype=float)
    f1 = np.asarray(flipper, dtype=float)
    n = min(th.size, tth.size, f1.size)

    usable = np.isfinite(th[:n]) & np.isfinite(tth[:n])
    if written is not None:
        w = np.asarray(written, dtype=bool)
        nw = min(n, w.size)
        w_mask = np.zeros(n, dtype=bool)
        w_mask[:nw] = w[:nw]
        usable &= w_mask

    f2_active: np.ndarray | None = None
    if flipper2 is not None:
        f2_arr = np.asarray(flipper2, dtype=float)
        n_eff = min(n, f2_arr.size)
        if n_eff > 0 and has_four_channel_flippers(f1[:n_eff], f2_arr[:n_eff], written=usable[:n_eff]):
            n = n_eff
            usable = usable[:n]
            f2_active = f2_arr[:n]

    if f2_active is not None:
        if pair_key == "nsf":
            ups = np.flatnonzero(usable & (f1[:n] == 1) & (f2_active == 1))
            downs = np.flatnonzero(usable & (f1[:n] == 0) & (f2_active == 0))
        else:
            ups = np.flatnonzero(usable & (f1[:n] == 1) & (f2_active == 0))
            downs = np.flatnonzero(usable & (f1[:n] == 0) & (f2_active == 1))
    else:
        if pair_key == "sf":
            empty = np.zeros(0, dtype=int)
            return empty, empty.copy()
        ups = np.flatnonzero(usable & (f1[:n] == 1))
        downs = np.flatnonzero(usable & (f1[:n] == 0))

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
    up_uncertainty: np.ndarray | None = None
    down_uncertainty: np.ndarray | None = None


def spin_asymmetry(counts, up, down, mode: str = "raw", *, exposure=None, monitor=None,
                   monitor_variance=None, min_counts: float = 0.0, units: str | None = None) -> AsymmetryMap:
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
                        units=units or "spin asymmetry (u−d)/(u+d)", warnings=warnings,
                        partner_indices=down, low_count_mask=low, min_counts=float(min_counts),
                        up_values=iu.values, down_values=idn.values,
                        up_uncertainty=iu.standard_uncertainty, down_uncertainty=idn.standard_uncertainty)


__all__ = [
    "AsymmetryMap",
    "CANONICAL_POLARIZATION_ORDER",
    "POLARIZATION_ALIASES",
    "SummedSpinMap",
    "canonical_pol_tag",
    "describe_scan_polarization",
    "detect_scan_polarization_mode",
    "has_four_channel_flippers",
    "has_two_channel_flipper",
    "pair_spin_frames",
    "select_frames",
    "select_reduced_channels",
    "spin_asymmetry",
    "spin_style_family",
    "split_indices_by_flipper",
    "sum_spin_frames",
]
