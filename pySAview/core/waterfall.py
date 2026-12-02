"""Display-only waterfall ordering and affine transforms."""
from pathlib import Path
import re
import numpy as np


def waterfall_order(paths):
    """Numbered scans first, ascending; other files retain load order."""
    def key(item):
        index, path = item
        name = Path(path).name
        match = (
            re.fullmatch(r"([0-9]+)\.(?:nxs|nexus|h5|hdf5|hdf)", name, re.IGNORECASE)
            or re.match(
                r"^([0-9]+)(?:_(?:psd(?:_(?:uu|dd|ud|du|u|d))?|u_off|d_on|uu|dd|ud|du|u|d|SFM_Data_reduction_summary|Data_reduction_summary)\b|\s*\([^)]*\)\s*SFM\.dat$|\.dat$)",
                name,
                re.IGNORECASE,
            )
        )
        return (0, int(match[1]), index) if match else (1, index, index)
    return [path for _, path in sorted(enumerate(paths), key=key)]


def display_values(values, rank, spacing, mode):
    """Transform central values or interval endpoints without mutating data."""
    if values is None:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        if mode == "log":
            return np.asarray(values) * np.power(10.0, rank * spacing)
        return np.asarray(values) + rank * spacing
