"""Local UI preferences only: no measurement files or ROI state."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QSettings, QSignalBlocker, Qt
from PyQt6.QtWidgets import QAbstractButton, QApplication, QComboBox, QDoubleSpinBox, QSpinBox

from pySAview.core.curve_colors import DEFAULT_SHADE_RANGE
from pySAview.ui.plot_tools import ExportPreferences, set_last_export_directory
from pySAview.ui.theme import (
    DEFAULT_PLOT_FONT_SIZE,
    DEFAULT_UI_FONT_SIZE,
    MAX_UI_FONT_SIZE,
    MIN_UI_FONT_SIZE,
)

VALID_UI_SCALES: tuple[str, ...] = ("auto", "1.0", "1.15", "1.25", "1.5", "1.75", "2.0")
VALID_AUTO_REFRESH_INTERVALS: tuple[int, ...] = (10, 15, 30, 60, 120, 300)
DEFAULT_WINDOW_SIZE: tuple[int, int] = (1300, 860)
DEFAULT_AUTO_REFRESH_INTERVAL_S: int = 30
MIN_WINDOW_WIDTH: int = 640
MIN_WINDOW_HEIGHT: int = 480
MAX_RECENT_PATHS: int = 10


def _sanitize_recent_paths(value: Any) -> list[str]:
    """Return up to ``MAX_RECENT_PATHS`` unique non-empty file path strings."""
    if not isinstance(value, (list, tuple)):
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        norm = os.path.normcase(os.path.normpath(text))
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(text)
        if len(cleaned) >= MAX_RECENT_PATHS:
            break
    return cleaned


def _read_raw_preferences(settings: QSettings | None = None) -> dict[str, Any]:
    store = settings if settings is not None else QSettings("ILL SuperADAM", "pySAview")
    try:
        data = json.loads(store.value("preferences", "{}"))
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != 1:
        return {}
    return data


def _sanitize_scale_factor(value: Any) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned == "auto":
            return "auto"
        if cleaned in VALID_UI_SCALES:
            return cleaned
        try:
            num = float(cleaned)
        except ValueError:
            return "auto"
        if math.isfinite(num) and 0.75 <= num <= 3.0:
            return f"{num:g}"
    elif type(value) in (int, float) and math.isfinite(value) and 0.75 <= float(value) <= 3.0:
        return f"{float(value):g}"
    return "auto"


def read_saved_scale_factor(settings: QSettings | None = None) -> str:
    """Return the persisted UI scale factor string (``'auto'`` or numeric scale)."""
    data = _read_raw_preferences(settings)
    return _sanitize_scale_factor(data.get("ui_scale_factor"))


def apply_saved_scale_factor_env(settings: QSettings | None = None) -> str | None:
    """Apply persisted ``QT_SCALE_FACTOR`` before ``QApplication`` is constructed.

    Respects any externally set ``QT_SCALE_FACTOR`` environment variable.
    """
    if os.environ.get("QT_SCALE_FACTOR"):
        return None
    scale = read_saved_scale_factor(settings)
    if scale != "auto":
        os.environ["QT_SCALE_FACTOR"] = scale
        return scale
    return None


def controls(window) -> dict[str, Any]:
    chart = window.view_charts
    # Note: combo_spin is intentionally excluded from global QSettings (matching
    # Detector Image and 2D Map) so a restrictive filter like "NSF only" never
    # silently hides 4-channel ud/du curves on a later fresh launch. Per-session
    # spin filtering is preserved in .pysaview.h5 sessions via get_session_state().
    result = {
        name: getattr(chart, name)
        for name in (
            "combo_norm",
            "combo_uncertainty",
            "combo_sigma",
            "combo_style",
            "combo_symbol_mode",
            "spin_wavelength",
            "spin_reference_rate",
            "chk_log_x",
            "chk_log_y",
            "chk_errors",
            "chk_show_legend",
            "spin_legend_font_size",
            "spin_axis_font_size",
            "chk_show_data_panel",
            "chk_waterfall",
            "combo_waterfall_mode",
            "spin_waterfall_spacing",
            "combo_dat_angle",
        )
    }
    for spin, items in chart.spin_style_controls.items():
        for name in ("colormap", "symbol", "line_style", "line_width", "marker_size"):
            result[f"{spin}/{name}"] = items[name]
    for name in ("combo_cmap", "chk_log_img", "chk_show_roi"):
        result[f"detector/{name}"] = getattr(window.view_detector, name)
    for name in ("combo_cmap", "chk_log", "chk_show_roi", "combo_norm", "combo_axes", "spin_wavelength"):
        result[f"offspec/{name}"] = getattr(window.view_offspec, name)
    return result


# Backward-compatible QSettings aliases for renamed UI control keys and values.
_LEGACY_CONTROL_KEY_ALIASES: dict[str, str] = {
    "offspec/combo_axes": "offspec/combo_y_axis",
}
_LEGACY_COMBO_VALUE_ALIASES: dict[str, dict[str, str]] = {
    "combo_norm": {"monitor_time": "monitor_cps"},
}


def capture_control_values(window) -> dict[str, Any]:
    """Snapshot current values of all tracked UI preference widgets."""
    values: dict[str, Any] = {}
    for name, widget in controls(window).items():
        if isinstance(widget, QAbstractButton):
            values[name] = widget.isChecked()
        elif isinstance(widget, QComboBox):
            values[name] = widget.currentData() if widget.currentData() is not None else widget.currentText()
        else:
            values[name] = widget.value()
    return values


def _apply_control_values(window, saved: dict[str, Any]) -> None:
    widgets = controls(window)
    blockers = [QSignalBlocker(w) for w in widgets.values()]
    for name, widget in widgets.items():
        if name in saved:
            value = saved.get(name)
        elif name in _LEGACY_CONTROL_KEY_ALIASES and _LEGACY_CONTROL_KEY_ALIASES[name] in saved:
            value = saved.get(_LEGACY_CONTROL_KEY_ALIASES[name])
        else:
            continue
        if isinstance(widget, QAbstractButton) and type(value) is bool:
            widget.setChecked(value)
        elif isinstance(widget, QComboBox):
            if isinstance(value, str):
                value = _LEGACY_COMBO_VALUE_ALIASES.get(name, {}).get(value, value)
            index = widget.findData(value)
            if index < 0 and isinstance(value, str):
                index = widget.findText(value)
            if index >= 0:
                widget.setCurrentIndex(index)
        elif (
            isinstance(widget, (QDoubleSpinBox, QSpinBox))
            and type(value) in (float, int)
            and math.isfinite(value)
            and widget.minimum() <= value <= widget.maximum()
        ):
            widget.setValue(int(round(value)) if isinstance(widget, QSpinBox) else value)
    del blockers


def _current_window_size(window) -> list[int]:
    if window.isMaximized() and window.normalGeometry().isValid():
        sz = window.normalGeometry().size()
    else:
        sz = window.size()
    w = max(MIN_WINDOW_WIDTH, int(sz.width()))
    h = max(MIN_WINDOW_HEIGHT, int(sz.height()))
    return [w, h]


def _clamp_window_size(width: int, height: int) -> tuple[int, int]:
    w = max(MIN_WINDOW_WIDTH, int(width))
    h = max(MIN_WINDOW_HEIGHT, int(height))
    app = QApplication.instance()
    screen = app.primaryScreen() if app is not None else None
    if screen is not None:
        avail = screen.availableGeometry()
        if avail.width() >= MIN_WINDOW_WIDTH and avail.height() >= MIN_WINDOW_HEIGHT:
            w = min(w, avail.width())
            h = min(h, avail.height())
    return w, h


def save_preferences(window) -> None:
    values = capture_control_values(window)
    export_prefs: ExportPreferences = getattr(window, "export_prefs", ExportPreferences())
    dat_unit = window.view_charts.combo_dat_angle.currentData() or export_prefs.dat_angle_unit or "Qz"
    export_prefs.dat_angle_unit = str(dat_unit)
    plot_font_size = int(round(window.view_charts.spin_axis_font_size.value()))

    data = dict(
        version=1,
        controls=values,
        dark=bool(window.is_dark_mode),
        directory=str(window.last_load_directory),
        last_export_directory=str(getattr(window, "last_export_directory", "") or ""),
        last_session_directory=str(getattr(window, "last_session_directory", "") or ""),
        shades=list(window.view_charts.shade_range),
        ui_font_size=int(getattr(window, "ui_font_size", DEFAULT_UI_FONT_SIZE)),
        ui_scale_factor=_sanitize_scale_factor(getattr(window, "ui_scale_factor", "auto")),
        plot_font_size=plot_font_size,
        remember_window_size=bool(getattr(window, "remember_window_size", True)),
        window_size=_current_window_size(window),
        window_maximized=bool(window.isMaximized()),
        auto_refresh_enabled=bool(getattr(window, "auto_refresh_enabled", False)),
        auto_refresh_interval_s=int(getattr(window, "auto_refresh_interval_s", DEFAULT_AUTO_REFRESH_INTERVAL_S)),
        recent_paths=_sanitize_recent_paths(getattr(window, "recent_paths", [])),
        export=dict(
            light_background=bool(export_prefs.light_background),
            png_scale=int(export_prefs.png_scale),
            dat_angle_unit=str(export_prefs.dat_angle_unit),
            include_resolution=bool(export_prefs.include_resolution),
            directory=str(export_prefs.export_directory),
        ),
    )
    window.settings.setValue("preferences", json.dumps(data, allow_nan=False))
    window.settings.sync()


def restore_preferences(window) -> None:
    data = _read_raw_preferences(window.settings)
    if not data:
        if hasattr(window, "last_export_directory"):
            window.last_export_directory = ""
        if hasattr(window, "last_session_directory"):
            window.last_session_directory = ""
        set_last_export_directory("")
        if hasattr(window, "recent_paths"):
            window.recent_paths = _sanitize_recent_paths(window.recent_paths)
        if hasattr(window, "_rebuild_recent_menu"):
            window._rebuild_recent_menu()
        if hasattr(window, "_apply_user_preferences"):
            window._apply_user_preferences(save=False)
        return

    directory = data.get("directory")
    if isinstance(directory, str):
        window.last_load_directory = directory

    last_export_dir = data.get("last_export_directory")
    if isinstance(last_export_dir, str):
        window.last_export_directory = last_export_dir.strip()
    elif hasattr(window, "last_export_directory"):
        window.last_export_directory = ""

    last_session_dir = data.get("last_session_directory")
    if isinstance(last_session_dir, str):
        window.last_session_directory = last_session_dir.strip()
    elif hasattr(window, "last_session_directory"):
        window.last_session_directory = ""

    window.recent_paths = _sanitize_recent_paths(data.get("recent_paths", []))
    if hasattr(window, "_rebuild_recent_menu"):
        window._rebuild_recent_menu()

    saved = data.get("controls", {})
    if isinstance(saved, dict):
        _apply_control_values(window, saved)

    shades = data.get("shades")
    if (
        isinstance(shades, list)
        and len(shades) == 2
        and all(type(x) in (int, float) and math.isfinite(x) for x in shades)
        and 0 <= shades[0] <= shades[1] <= 1
    ):
        window.view_charts._on_shade_range_changed(*shades)

    # Appearance & scaling
    ui_font = data.get("ui_font_size")
    if type(ui_font) in (int, float) and math.isfinite(ui_font):
        window.ui_font_size = max(MIN_UI_FONT_SIZE, min(MAX_UI_FONT_SIZE, int(round(ui_font))))

    window.ui_scale_factor = _sanitize_scale_factor(data.get("ui_scale_factor"))

    plot_font = data.get("plot_font_size")
    if type(plot_font) in (int, float) and math.isfinite(plot_font) and 6 <= plot_font <= 32:
        with QSignalBlocker(window.view_charts.spin_axis_font_size):
            window.view_charts.spin_axis_font_size.setValue(int(round(plot_font)))
    window.plot_font_size = int(round(window.view_charts.spin_axis_font_size.value()))

    # Window geometry preference (safe clamp to screen bounds)
    if type(data.get("remember_window_size")) is bool:
        window.remember_window_size = data["remember_window_size"]
    if window.remember_window_size:
        win_sz = data.get("window_size")
        if (
            isinstance(win_sz, list)
            and len(win_sz) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in win_sz)
            and MIN_WINDOW_WIDTH <= win_sz[0] <= 16384
            and MIN_WINDOW_HEIGHT <= win_sz[1] <= 16384
        ):
            w, h = _clamp_window_size(int(round(win_sz[0])), int(round(win_sz[1])))
            window.resize(w, h)
        if data.get("window_maximized") is True:
            window.setWindowState(window.windowState() | Qt.WindowState.WindowMaximized)

    # Import folder auto-refresh
    if type(data.get("auto_refresh_enabled")) is bool:
        window.auto_refresh_enabled = data["auto_refresh_enabled"]
    interval = data.get("auto_refresh_interval_s")
    if type(interval) in (int, float) and math.isfinite(interval) and 5 <= interval <= 3600:
        window.auto_refresh_interval_s = int(round(interval))

    # Export defaults
    exp = data.get("export")
    if isinstance(exp, dict):
        prefs = ExportPreferences(
            light_background=bool(exp.get("light_background")) if type(exp.get("light_background")) is bool else False,
            png_scale=int(exp["png_scale"]) if exp.get("png_scale") in (1, 2, 3) else 1,
            dat_angle_unit=str(exp["dat_angle_unit"])
            if exp.get("dat_angle_unit") in ("Qz", "Degrees", "Radians")
            else str(window.view_charts.combo_dat_angle.currentData() or "Qz"),
            include_resolution=bool(exp.get("include_resolution"))
            if type(exp.get("include_resolution")) is bool
            else True,
            export_directory=str(exp.get("directory", "")).strip() if isinstance(exp.get("directory"), str) else "",
        )
        window.export_prefs = prefs
        idx = window.view_charts.combo_dat_angle.findData(prefs.dat_angle_unit)
        if idx >= 0:
            with QSignalBlocker(window.view_charts.combo_dat_angle):
                window.view_charts.combo_dat_angle.setCurrentIndex(idx)
        with QSignalBlocker(window.view_charts.chk_include_resolution):
            window.view_charts.chk_include_resolution.setChecked(prefs.include_resolution)

    chart = window.view_charts
    chart.combo_waterfall_mode.setEnabled(chart.chk_waterfall.isChecked())
    chart.spin_waterfall_spacing.setEnabled(chart.chk_waterfall.isChecked())
    chart.bottom_tabs.setVisible(chart.chk_show_data_panel.isChecked())
    chart._on_axis_or_setting_changed()
    window.view_detector._on_cmap_changed(window.view_detector.combo_cmap.currentText())
    window.view_offspec._on_cmap_changed(window.view_offspec.combo_cmap.currentText())
    window.view_offspec._sync_axis_dependent_controls()
    window.view_offspec._set_enabled(False)
    if type(data.get("dark")) is bool:
        window.act_dark_mode.setChecked(data["dark"])
    if hasattr(window, "_apply_user_preferences"):
        window._apply_user_preferences(save=False)
    set_last_export_directory(getattr(window, "last_export_directory", ""))


def reset_preferences(window) -> None:
    """Restore all UI preferences to factory defaults without unloading scans or touching ROIs."""
    defaults = getattr(window, "_default_control_values", None)
    if isinstance(defaults, dict) and defaults:
        _apply_control_values(window, defaults)

    window.view_charts._on_shade_range_changed(*DEFAULT_SHADE_RANGE)
    window.ui_font_size = DEFAULT_UI_FONT_SIZE
    window.ui_scale_factor = "auto"
    window.plot_font_size = DEFAULT_PLOT_FONT_SIZE
    with QSignalBlocker(window.view_charts.spin_axis_font_size):
        window.view_charts.spin_axis_font_size.setValue(DEFAULT_PLOT_FONT_SIZE)
    window.remember_window_size = True
    window.auto_refresh_enabled = False
    window.auto_refresh_interval_s = DEFAULT_AUTO_REFRESH_INTERVAL_S
    window.export_prefs = ExportPreferences()
    window.last_load_directory = str(Path.home())
    window.last_export_directory = ""
    window.last_session_directory = ""
    set_last_export_directory("")
    window.recent_paths = []
    if hasattr(window, "_rebuild_recent_menu"):
        window._rebuild_recent_menu()

    with QSignalBlocker(window.view_charts.combo_dat_angle):
        idx = window.view_charts.combo_dat_angle.findData("Qz")
        if idx >= 0:
            window.view_charts.combo_dat_angle.setCurrentIndex(idx)
    if not window.loaded_scans:
        with QSignalBlocker(window.view_charts.chk_include_resolution):
            window.view_charts.chk_include_resolution.setChecked(True)

    chart = window.view_charts
    with QSignalBlocker(chart.combo_legend_param):
        lp_idx = chart.combo_legend_param.findData("run")
        if lp_idx >= 0:
            chart.combo_legend_param.setCurrentIndex(lp_idx)
    if hasattr(chart, "spin_style_filter_buttons") and "auto" in chart.spin_style_filter_buttons:
        chart._spin_style_filter_mode = "auto"
        with QSignalBlocker(chart.spin_style_filter_buttons["auto"]):
            chart.spin_style_filter_buttons["auto"].setChecked(True)
    chart.combo_waterfall_mode.setEnabled(chart.chk_waterfall.isChecked())
    chart.spin_waterfall_spacing.setEnabled(chart.chk_waterfall.isChecked())
    chart.bottom_tabs.setVisible(chart.chk_show_data_panel.isChecked())
    chart._on_axis_or_setting_changed()
    window.view_detector._on_cmap_changed(window.view_detector.combo_cmap.currentText())
    if hasattr(window.view_detector, "_refresh_current_frame"):
        window.view_detector._refresh_current_frame()
    window.view_offspec._on_cmap_changed(window.view_offspec.combo_cmap.currentText())
    if hasattr(window.view_offspec, "_sync_axis_dependent_controls"):
        window.view_offspec._sync_axis_dependent_controls()
    if getattr(window.view_offspec, "_map", None) is not None and hasattr(window.view_offspec, "_render_map"):
        window.view_offspec._render_map()

    window.act_dark_mode.setChecked(False)
    window.is_dark_mode = False
    if hasattr(window, "_apply_user_preferences"):
        window._apply_user_preferences(save=True)
    else:
        save_preferences(window)
