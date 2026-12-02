"""Shared plot toolbar buttons and guarded plot-image export.

Every plot in the application uses the same icon-only tool buttons and the same
image export path (toolbar button, File ▸ Export and the right-click menu). All
writes go through :func:`validate_output_path`, so a measurement file can never
be selected as an export destination.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSize
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QPushButton, QWidget

from pySAview.core.source_safety import validate_output_path
from pySAview.ui.theme import apply_plot_theme

_SUPERSCRIPT_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def format_scientific_tick(value: float, *, is_log_exponent: bool = False) -> str:
    """Format a Y-axis tick consistently in scientific ``10ⁿ`` / ``m×10ⁿ`` notation.

    Unlike default ``%g`` formatting (which prints ``0.001`` for ``10⁻³`` and
    ``1e-05`` for ``10⁻⁵``), every decade from ``10⁻¹²`` through ``10¹²`` uses
    consistent ``10ⁿ`` superscripts (e.g. ``10⁻⁴``, ``10⁻³``, ``10⁻²``, ``10⁻¹``,
    ``10⁰``, ``10¹``).
    """
    if not math.isfinite(value):
        return ""
    if is_log_exponent:
        nearest = round(value)
        if abs(value - nearest) < 1e-6:
            return f"10{str(int(nearest)).translate(_SUPERSCRIPT_MAP)}"
        if abs(value) > 308.0:
            return ""
        actual = 10.0 ** value
        if not math.isfinite(actual) or actual <= 0.0:
            return ""
        exp = int(math.floor(value))
        mant = actual / (10.0 ** exp)
        if round(mant, 2) >= 10.0:
            exp += 1
            mant = 1.0
        exp_str = str(exp).translate(_SUPERSCRIPT_MAP)
        if abs(mant - 1.0) < 1e-3:
            return f"10{exp_str}"
        mant_str = f"{mant:.2g}"
        return f"{mant_str}×10{exp_str}"

    if value == 0.0:
        return "0"
    sign = "−" if value < 0.0 else ""
    mag = abs(value)
    exp = int(math.floor(math.log10(mag)))
    mant = mag / (10.0 ** exp)
    if round(mant, 3) >= 10.0:
        exp += 1
        mant = 1.0
    exp_str = str(exp).translate(_SUPERSCRIPT_MAP)
    if abs(mant - 1.0) < 1e-6:
        return f"{sign}10{exp_str}"
    mant_str = f"{mant:.3g}"
    return f"{sign}{mant_str}×10{exp_str}"


class ScientificAxisItem(pg.AxisItem):
    """PyQtGraph axis that consistently labels ticks in scientific ``10ⁿ`` notation."""

    def __init__(self, *args, linear_scientific: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._linear_scientific = bool(linear_scientific)

    def logTickStrings(self, values, scale, spacing):
        scale_val = float(scale) if scale is not None else 1.0
        log_scale = math.log10(scale_val) if scale_val > 0.0 else 0.0
        labels: list[str] = []
        for v in values:
            exp_val = float(v) + log_scale
            if spacing is not None and spacing >= 1.0 and abs(exp_val - round(exp_val)) >= 1e-6:
                labels.append("")
            else:
                labels.append(format_scientific_tick(exp_val, is_log_exponent=True))
        return labels

    def tickStrings(self, values, scale, spacing):
        if self.logMode:
            return self.logTickStrings(values, scale, spacing)
        if not self._linear_scientific:
            return super().tickStrings(values, scale, spacing)
        scale_val = float(scale) if scale is not None else 1.0
        return [format_scientific_tick(float(v) * scale_val, is_log_exponent=False) for v in values]

IMAGE_FILTERS = "PNG image (*.png);;SVG vector image (*.svg)"
TABLE_FILTERS = "Tab-delimited text (*.txt);;Tab-delimited data (*.dat);;Tab-separated values (*.tsv)"


@dataclass
class ExportPreferences:
    """Persistent user defaults applied to figure and data exports."""

    light_background: bool = False
    png_scale: int = 1
    dat_angle_unit: str = "Qz"
    include_resolution: bool = True
    export_directory: str = ""


_EXPORT_PREFS = ExportPreferences()
_LAST_EXPORT_DIRECTORY: str = ""


def _existing_directory(raw: Path | str | None) -> Path | None:
    """Return ``raw`` (or its nearest existing ancestor directory) when valid."""
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        path = Path(text)
    except (TypeError, ValueError):
        return None
    if path.is_dir():
        return path
    for parent in path.parents:
        if parent.is_dir():
            return parent
    return None


def get_last_export_directory() -> str:
    """Return the most recently used save/export directory (empty if unset)."""
    return _LAST_EXPORT_DIRECTORY


def set_last_export_directory(directory: Path | str | None) -> None:
    """Set or clear the remembered save/export directory."""
    global _LAST_EXPORT_DIRECTORY
    _LAST_EXPORT_DIRECTORY = str(directory or "").strip()


def resolve_dialog_directory(parent: QWidget | None, *, prefer_export: bool = True) -> Path | None:
    """Pick the best starting folder for a save/export/ROI file dialog.

    Order when ``prefer_export=True``:
    1. Most recently used save/export directory (on the parent window, or module fallback).
    2. Explicit default export folder configured in Preferences.
    3. Most recently used open/import directory on the parent window.
    """
    win = parent.window() if isinstance(parent, QWidget) else None
    candidates: list[str] = []
    if prefer_export:
        if win is not None and hasattr(win, "last_export_directory"):
            win_exp = str(getattr(win, "last_export_directory", "") or "").strip()
            if win_exp:
                candidates.append(win_exp)
        elif _LAST_EXPORT_DIRECTORY:
            candidates.append(_LAST_EXPORT_DIRECTORY)
        if _EXPORT_PREFS.export_directory:
            candidates.append(_EXPORT_PREFS.export_directory)
    if win is not None and hasattr(win, "last_load_directory"):
        win_load = str(getattr(win, "last_load_directory", "") or "").strip()
        if win_load:
            candidates.append(win_load)
    if not prefer_export and _EXPORT_PREFS.export_directory:
        candidates.append(_EXPORT_PREFS.export_directory)
    for raw in candidates:
        found = _existing_directory(raw)
        if found is not None:
            return found
    return None


def record_export_directory(parent: QWidget | None, path: Path | str) -> None:
    """Remember the directory of a confirmed save/export/ROI destination."""
    if not path:
        return
    try:
        resolved = Path(path).resolve()
    except OSError:
        resolved = Path(path)
    folder = resolved if resolved.is_dir() else resolved.parent
    folder_str = str(folder)
    if not folder_str:
        return
    set_last_export_directory(folder_str)
    win = parent.window() if isinstance(parent, QWidget) else None
    if win is not None and hasattr(win, "last_export_directory"):
        win.last_export_directory = folder_str


def get_export_preferences() -> ExportPreferences:
    """Return a copy of the active global export preferences."""
    return ExportPreferences(
        light_background=_EXPORT_PREFS.light_background,
        png_scale=_EXPORT_PREFS.png_scale,
        dat_angle_unit=_EXPORT_PREFS.dat_angle_unit,
        include_resolution=_EXPORT_PREFS.include_resolution,
        export_directory=_EXPORT_PREFS.export_directory,
    )


def set_export_preferences(prefs: ExportPreferences) -> None:
    """Update active global export preferences (validated and clamped)."""
    prev_dir = _EXPORT_PREFS.export_directory
    _EXPORT_PREFS.light_background = bool(prefs.light_background)
    scale = int(prefs.png_scale) if isinstance(prefs.png_scale, (int, float)) else 1
    _EXPORT_PREFS.png_scale = scale if scale in (1, 2, 3) else 1
    unit = str(prefs.dat_angle_unit)
    _EXPORT_PREFS.dat_angle_unit = unit if unit in ("Qz", "Degrees", "Radians") else "Qz"
    _EXPORT_PREFS.include_resolution = bool(prefs.include_resolution)
    new_dir = str(prefs.export_directory or "").strip()
    _EXPORT_PREFS.export_directory = new_dir
    if new_dir != prev_dir:
        set_last_export_directory("")


def tool_button(tooltip: str, *, checkable: bool = False) -> QPushButton:
    """Compact icon-only plot tool button (the name lives in the tooltip)."""
    button = QPushButton()
    button.setToolTip(tooltip)
    button.setAccessibleName(tooltip.split(":")[0])
    button.setFixedSize(34, 30)
    button.setIconSize(QSize(18, 18))
    button.setCheckable(checkable)
    return button


def ask_output_path(parent: QWidget | None, title: str, default_name: str, filters: str,
                    source_paths: Iterable[str]) -> Path | None:
    """Ask for a destination; adds the selected filter's extension and applies the source guard.

    Returns None when cancelled. Raises ValueError for a forbidden destination.
    """
    suggested = default_name
    if not Path(default_name).is_absolute():
        start_dir = resolve_dialog_directory(parent, prefer_export=True)
        if start_dir is not None:
            suggested = str(start_dir / Path(default_name).name)
    path, selected = QFileDialog.getSaveFileName(parent, title, suggested, filters)
    if not path:
        return None
    target = Path(path)
    if not target.suffix:
        start = (selected or "").find("*.")
        suffix = selected[start + 1:].split(")")[0].split()[0] if start >= 0 else Path(default_name).suffix
        target = target.with_suffix(suffix or Path(default_name).suffix)
    validate_output_path(target, [p for p in source_paths if p])
    record_export_directory(parent, target.parent)
    return target


def _owning_plot_widget(plot_item) -> pg.PlotWidget | None:
    scene = plot_item.scene() if hasattr(plot_item, "scene") else None
    if scene is None:
        return None
    for view in scene.views():
        if isinstance(view, pg.PlotWidget):
            return view
    return None


def _current_plot_font_pt(plot_item) -> float | None:
    left_ax = plot_item.getAxis("left") if hasattr(plot_item, "getAxis") else None
    if left_ax is None:
        return None
    font = getattr(left_ax, "style", {}).get("tickFont")
    if font is not None and font.pointSizeF() > 0:
        return float(font.pointSizeF())
    return None


def save_plot_image(
    plot_item,
    target: Path,
    *,
    light_background: bool | None = None,
    png_scale: int | None = None,
) -> None:
    """Render a PlotItem (axes, legend, colour bar) to PNG or SVG."""
    use_light = _EXPORT_PREFS.light_background if light_background is None else bool(light_background)
    scale = _EXPORT_PREFS.png_scale if png_scale is None else int(png_scale)
    if scale not in (1, 2, 3):
        scale = 1

    pw = _owning_plot_widget(plot_item)
    switched_from_dark = False
    saved_font_pt: float | None = None
    saved_x_grid: bool = True
    saved_y_grid: bool = True

    if use_light and pw is not None:
        bg_color = pw.backgroundBrush().color()
        if bg_color.lightness() < 128:
            switched_from_dark = True
            saved_font_pt = _current_plot_font_pt(plot_item)
            bottom_ax = plot_item.getAxis("bottom")
            left_ax = plot_item.getAxis("left")
            saved_x_grid = bool(getattr(bottom_ax, "grid", False))
            saved_y_grid = bool(getattr(left_ax, "grid", False))
            apply_plot_theme(pw, is_dark=False, font_size_pt=saved_font_pt)
            pw.showGrid(x=saved_x_grid, y=saved_y_grid, alpha=0.3 if (saved_x_grid or saved_y_grid) else 0.0)

    try:
        suffix = Path(target).suffix.lower()
        if suffix == ".png":
            from pyqtgraph.exporters import ImageExporter
            exporter = ImageExporter(plot_item)
            rect = plot_item.sceneBoundingRect()
            if scale > 1 and rect.width() > 0:
                exporter.parameters()["width"] = max(1, int(round(rect.width() * scale)))
            ok = exporter.export(str(target))
            if ok is False or not Path(target).is_file():
                raise OSError(f"Could not write PNG output: {target}")
            return
        if suffix != ".svg":
            raise ValueError("Choose a .png or .svg output file")
        # Render through Qt directly: pyqtgraph's SVG post-processor cannot parse some
        # paths generated by current Qt versions.
        from PyQt6.QtSvg import QSvgGenerator
        scene = plot_item.scene()
        rect = plot_item.sceneBoundingRect()
        bounds = QRectF(0, 0, rect.width(), rect.height())
        generator = QSvgGenerator()
        generator.setFileName(str(target))
        generator.setSize(QSize(math.ceil(rect.width()), math.ceil(rect.height())))
        generator.setViewBox(bounds)
        painter = QPainter(generator)
        if not painter.isActive():
            raise OSError("Could not open SVG output")
        try:
            plot_item.setExportMode(True, {"antialias": True})
            views = scene.views()
            if views:
                painter.fillRect(bounds, views[0].backgroundBrush())
            scene.render(painter, bounds, rect)
        finally:
            painter.end()
            plot_item.setExportMode(False)
    finally:
        if switched_from_dark and pw is not None:
            apply_plot_theme(pw, is_dark=True, font_size_pt=saved_font_pt)
            pw.showGrid(x=saved_x_grid, y=saved_y_grid, alpha=0.22 if (saved_x_grid or saved_y_grid) else 0.0)


def export_plot_image(parent: QWidget | None, plot_item, default_name: str,
                      source_paths: Iterable[str], title: str = "Export Plot Image") -> Path | None:
    """Ask for a PNG/SVG destination and save the plot; errors are reported in a dialog."""
    try:
        target = ask_output_path(parent, title, default_name, IMAGE_FILTERS, source_paths)
        if target is None:
            return None
        save_plot_image(plot_item, target)
        return target
    except Exception as error:  # noqa: BLE001 - shown to the user
        QMessageBox.critical(parent, "Export Failed", f"Failed to save image:\n{error}")
        return None


def install_context_export(plot_widget, default_name: Callable[[], str] | str,
                           source_paths: Callable[[], Iterable[str]]) -> None:
    """Route the plot's right-click "Export…" entry through the guarded image export.

    pyqtgraph's own export dialog writes without our source-file guard and can
    export display-shifted data as numbers; numerical exports live in File ▸ Export.
    """
    scene = plot_widget.scene()
    if not scene.contextMenu:
        return
    action = scene.contextMenu[0]
    try:
        action.triggered.disconnect()
    except TypeError:
        pass
    action.setText("Export Image…")

    def _export() -> None:
        name = default_name() if callable(default_name) else default_name
        export_plot_image(plot_widget, plot_widget.getPlotItem(), name, source_paths())

    action.triggered.connect(_export)
