"""Source measurement files are read-only; derived outputs are separate."""
from pathlib import Path

SESSION_EXTENSION = ".pysaview.h5"
_MEASUREMENT_SUFFIXES = frozenset({".nxs", ".nexus", ".h5", ".hdf5", ".hdf"})


def is_session_extension(path: Path | str) -> bool:
    """Return True when ``path`` carries the compound ``.pysaview.h5`` session extension."""
    name = Path(path).name.lower()
    return name.endswith(SESSION_EXTENSION) and len(name) > len(SESSION_EXTENSION)


def validate_output_path(destination, source_paths=(), *, allow_session: bool = False):
    """Reject NeXus outputs and aliases of source files before opening for write.

    When ``allow_session=True``, only the compound ``.pysaview.h5`` extension is
    permitted past the HDF5/NeXus suffix guard. Plain ``.h5``, ``.nxs``,
    ``.nexus``, ``.hdf5``, ``.hdf``, and any collision (including hardlinks or
    symlinks) with ``source_paths`` are still rejected.
    """
    target = Path(destination)
    allow_this_h5 = bool(allow_session and is_session_extension(target))
    if not allow_this_h5 and target.suffix.lower() in _MEASUREMENT_SUFFIXES:
        raise ValueError("Measurement files are read-only. Choose a separate output file with the appropriate export extension.")
    resolved = target.resolve()
    allow_resolved_h5 = bool(allow_session and is_session_extension(resolved))
    if not allow_resolved_h5 and resolved.suffix.lower() in _MEASUREMENT_SUFFIXES:
        raise ValueError("Measurement files are read-only. Choose a separate output file with the appropriate export extension.")
    for source in source_paths:
        if not source:
            continue
        original = Path(source)
        if resolved == original.resolve() or (target.exists() and original.exists() and target.samefile(original)):
            raise ValueError("Cannot overwrite a source measurement file. Choose a separate output file.")
    return target
