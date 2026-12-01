"""Matplotlib-compatible palette sampling and marker symbols for SuperADAM spin families."""

from __future__ import annotations

from collections.abc import Mapping

from pySAview.core.colormaps import colormaps, to_hex

DATASET_SYMBOLS: tuple[str, ...] = ("o", "s", "t", "d", "+", "x", "star", "p", "h", "t1", "t2", "t3")

DEFAULT_SHADE_RANGE: tuple[float, float] = (0.35, 0.90)

SYMBOL_CHOICES: tuple[tuple[str, str], ...] = (
    ("Circle ●", "o"),
    ("Square ■", "s"),
    ("Triangle Up ▲", "t1"),
    ("Triangle Down ▼", "t"),
    ("Diamond ◆", "d"),
    ("Plus +", "+"),
    ("Cross ×", "x"),
    ("Star ★", "star"),
    ("Pentagon ⬟", "p"),
    ("Hexagon ⬢", "h"),
)

DEFAULT_SPIN_FAMILY_SYMBOLS: dict[str, str] = {
    "nr": "o",
    "u": "o",
    "d": "s",
    "ud": "t1",
    "du": "d",
}

DEFAULT_SPIN_SYMBOLS: dict[str | None, str] = {
    "nr": "o",
    "u": "o",
    "uu": "o",
    "up": "o",
    "d": "s",
    "dd": "s",
    "down": "s",
    "ud": "t1",
    "du": "d",
    None: "o",
}


def palette_range(dark: bool = False) -> tuple[float, float]:
    """Return the safe default colormap shade range avoiding near-white and near-black ends."""
    return DEFAULT_SHADE_RANGE


def resolve_curve_symbol(
    spin: str | None,
    palette_index: int = 0,
    *,
    symbol_mode: str = "spin",
    spin_symbols: Mapping[str | None, str] | None = None,
) -> str:
    """Resolve the pyqtgraph marker symbol for a curve.

    Parameters
    ----------
    spin:
        Polarization channel key (``u``, ``uu``, ``d``, ``dd``, ``ud``, ``du``, or ``None``).
    palette_index:
        Stable index of the loaded scan used when ``symbol_mode == 'scan'`` or for unpolarized curves.
    symbol_mode:
        ``'spin'`` assigns symbols by spin family (default); ``'scan'`` assigns
        symbols per loaded scan using ``DATASET_SYMBOLS[palette_index]``.
    spin_symbols:
        Optional override mapping from spin family/channel keys (e.g. ``{'u': 'o', 'd': 's', 'ud': 't1', 'du': 'd'}``)
        to pyqtgraph symbol codes.
    """
    if symbol_mode == "scan":
        return DATASET_SYMBOLS[palette_index % len(DATASET_SYMBOLS)]

    mapping: dict[str | None, str] = dict(DEFAULT_SPIN_SYMBOLS)
    if spin_symbols:
        for key, sym in spin_symbols.items():
            if sym:
                mapping[key] = sym
        if "u" in spin_symbols and "uu" not in spin_symbols and spin_symbols["u"]:
            mapping["uu"] = spin_symbols["u"]
        if "d" in spin_symbols and "dd" not in spin_symbols and spin_symbols["d"]:
            mapping["dd"] = spin_symbols["d"]
        if "uu" in spin_symbols and "u" not in spin_symbols and spin_symbols["uu"]:
            mapping["u"] = spin_symbols["uu"]
        if "dd" in spin_symbols and "d" not in spin_symbols and spin_symbols["dd"]:
            mapping["d"] = spin_symbols["dd"]

    if spin is None:
        if spin_symbols:
            for key_opt in ("nr", None):
                if key_opt in spin_symbols and spin_symbols[key_opt]:
                    return spin_symbols[key_opt]
        return DATASET_SYMBOLS[palette_index % len(DATASET_SYMBOLS)]

    key = str(spin).strip().lower()
    if spin in mapping:
        return mapping[spin]
    if key in mapping:
        return mapping[key]
    return DATASET_SYMBOLS[palette_index % len(DATASET_SYMBOLS)]


def spin_palette(
    index: int = 0,
    count: int = 1,
    *,
    down: str = "Blues",
    up: str = "Reds",
    ud: str = "Greens",
    du: str = "Purples",
    nr: str = "viridis",
    dark: bool = False,
    shade_range: tuple[float, float] | None = None,
) -> dict[str, str]:
    """Sample evenly within the user-selected shade range.

    All spin families (``nr``/``all``, ``d``/``dd``, ``u``/``uu``, ``ud``,
    ``du``) use the same normalized position within their independently
    selected colormaps and the shared ``shade_range``.
    """
    count = max(1, count)
    fraction = index / max(1, count - 1) if count > 1 else 0.5
    low, high = shade_range if shade_range is not None else palette_range(dark)
    position = low + (high - low) * fraction
    down_hex = to_hex(colormaps[down](position))
    up_hex = to_hex(colormaps[up](position))
    ud_hex = to_hex(colormaps[ud](position))
    du_hex = to_hex(colormaps[du](position))
    nr_hex = to_hex(colormaps[nr](position))
    return {
        "down": down_hex,
        "up": up_hex,
        "dd": down_hex,
        "uu": up_hex,
        "ud": ud_hex,
        "du": du_hex,
        "nr": nr_hex,
        "all": nr_hex,
    }
