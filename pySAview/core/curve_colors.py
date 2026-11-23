"""Matplotlib-compatible palette sampling for SuperADAM 2- and 4-channel spin families."""

from pySAview.core.colormaps import colormaps, to_hex

DATASET_SYMBOLS = ("o", "s", "t", "d", "+", "x", "star", "p", "h", "t1", "t2", "t3")


def palette_range(dark=False):
    """Default to the full colormap in either theme."""
    return (0.0, 1.0)


def spin_palette(
    index=0,
    count=1,
    *,
    down="Blues",
    up="Reds",
    ud="Greens",
    du="Purples",
    dark=False,
    shade_range=None,
):
    """Sample evenly within the user-selected shade range.

    Visibility does not change a scan's index. All spin channels (``d``/``dd``,
    ``u``/``uu``, ``ud``, ``du``) use the same position in their independently
    selected colormaps.
    """
    count = max(1, count)
    fraction = index / max(1, count - 1) if count > 1 else 0.5
    low, high = shade_range if shade_range is not None else palette_range(dark)
    position = low + (high - low) * fraction
    down_hex = to_hex(colormaps[down](position))
    up_hex = to_hex(colormaps[up](position))
    ud_hex = to_hex(colormaps[ud](position))
    du_hex = to_hex(colormaps[du](position))
    return {
        "down": down_hex,
        "up": up_hex,
        "dd": down_hex,
        "uu": up_hex,
        "ud": ud_hex,
        "du": du_hex,
        "all": to_hex(colormaps["viridis"](0.25 + 0.6 * fraction)),
    }
