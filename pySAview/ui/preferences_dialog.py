"""Persistent User Preferences dialog (File ▸ Preferences…, Ctrl+,)."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pySAview.ui.flow_layout import refresh_combo_popups
from pySAview.ui.plot_tools import ExportPreferences, _existing_directory, set_last_export_directory
from pySAview.ui.preferences import (
    DEFAULT_AUTO_REFRESH_INTERVAL_S,
    VALID_AUTO_REFRESH_INTERVALS,
    reset_preferences,
)
from pySAview.ui.theme import (
    DEFAULT_PLOT_FONT_SIZE,
    DEFAULT_UI_FONT_SIZE,
    MAX_UI_FONT_SIZE,
    MIN_UI_FONT_SIZE,
    set_semantic_role,
)

_SCALE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Auto (OS default)", "auto"),
    ("100%", "1.0"),
    ("115%", "1.15"),
    ("125%", "1.25"),
    ("150%", "1.5"),
    ("175%", "1.75"),
    ("200%", "2.0"),
)

_INTERVAL_LABELS: dict[int, str] = {
    10: "Every 10 seconds",
    15: "Every 15 seconds",
    30: "Every 30 seconds",
    60: "Every 1 minute",
    120: "Every 2 minutes",
    300: "Every 5 minutes",
}

_PNG_SCALE_OPTIONS: tuple[tuple[str, int], ...] = (
    ("1× (Screen resolution)", 1),
    ("2× (High resolution)", 2),
    ("3× (Publication)", 3),
)

_DAT_ANGLE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Qz (Å⁻¹)", "Qz"),
    ("Degrees (°)", "Degrees"),
    ("Radians (rad)", "Radians"),
)


class PreferencesDialog(QDialog):
    """Modal dialog for managing persistent pySAview user preferences."""

    def __init__(self, main_window, parent: QWidget | None = None) -> None:
        super().__init__(parent or main_window)
        self._window = main_window
        self._initial_scale: str = str(getattr(main_window, "ui_scale_factor", "auto"))

        self.setWindowTitle("Preferences")
        self.setMinimumWidth(480)
        self.resize(520, 390)

        self._build_ui()
        self._load_from_window()
        self._apply_theme_styles()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_appearance_tab(), "Appearance & Window")
        self.tabs.addTab(self._build_import_tab(), "Import Folder")
        self.tabs.addTab(self._build_export_tab(), "Export Defaults")
        root.addWidget(self.tabs, 1)

        self.lbl_restart_hint = QLabel("")
        self.lbl_restart_hint.setWordWrap(True)
        self.lbl_restart_hint.setVisible(False)
        root.addWidget(self.lbl_restart_hint)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_reset = QPushButton("Reset to Defaults")
        self.btn_reset.setToolTip("Restore all preferences to factory defaults (keeps loaded scans and ROIs)")
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        btn_row.addWidget(self.btn_reset)

        btn_row.addStretch(1)

        self.btn_apply = QPushButton("Apply")
        self.btn_apply.clicked.connect(self.apply_to_window)
        btn_row.addWidget(self.btn_apply)

        self.btn_ok = QPushButton("OK")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_ok_clicked)
        btn_row.addWidget(self.btn_ok)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        root.addLayout(btn_row)

    def _build_appearance_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)

        self.combo_theme = QComboBox()
        self.combo_theme.addItem("Light", False)
        self.combo_theme.addItem("Dark", True)
        form.addRow("Theme:", self.combo_theme)

        self.spin_ui_font = QSpinBox()
        self.spin_ui_font.setRange(MIN_UI_FONT_SIZE, MAX_UI_FONT_SIZE)
        self.spin_ui_font.setSuffix(" px")
        self.spin_ui_font.setToolTip("Base interface font size (applies immediately on Apply/OK).")
        form.addRow("UI font size:", self.spin_ui_font)

        self.combo_ui_scale = QComboBox()
        for label, value in _SCALE_OPTIONS:
            self.combo_ui_scale.addItem(label, value)
        self.combo_ui_scale.setToolTip("Overall Qt interface scale factor (takes effect on next launch).")
        self.combo_ui_scale.currentIndexChanged.connect(self._update_restart_hint)
        form.addRow("UI scaling:", self.combo_ui_scale)

        self.spin_plot_font = QSpinBox()
        self.spin_plot_font.setRange(6, 32)
        self.spin_plot_font.setSuffix(" pt")
        self.spin_plot_font.setToolTip(
            "Default axis title and tick label font size across Scan Charts, Detector Image, and 2D Map."
        )
        form.addRow("Default plot font size:", self.spin_plot_font)

        layout.addLayout(form)

        self.chk_remember_window = QCheckBox("Remember window size between sessions")
        self.chk_remember_window.setToolTip(
            "Save and restore the main window size on launch (clamped safely to the active screen)."
        )
        layout.addWidget(self.chk_remember_window)

        self._lbl_appearance_hint = QLabel(
            "UI font size, theme, and plot font size update live. UI scaling applies on restart."
        )
        self._lbl_appearance_hint.setWordWrap(True)
        layout.addWidget(self._lbl_appearance_hint)
        layout.addStretch(1)
        return page

    def _build_import_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.chk_auto_refresh = QCheckBox("Automatically refresh the active import folder")
        self.chk_auto_refresh.setToolTip(
            "Periodically check the import folder for new, resized, modified, or removed files."
        )
        self.chk_auto_refresh.toggled.connect(self._on_auto_refresh_toggled)
        layout.addWidget(self.chk_auto_refresh)

        form = QFormLayout()
        form.setSpacing(8)
        self.combo_refresh_interval = QComboBox()
        for sec in VALID_AUTO_REFRESH_INTERVALS:
            self.combo_refresh_interval.addItem(_INTERVAL_LABELS.get(sec, f"Every {sec} s"), sec)
        form.addRow("Refresh interval:", self.combo_refresh_interval)
        layout.addLayout(form)

        self._lbl_import_hint = QLabel(
            "Auto-refresh runs only while an import folder is set, skips quietly when nothing has changed, "
            "and never interrupts a load already in progress."
        )
        self._lbl_import_hint.setWordWrap(True)
        layout.addWidget(self._lbl_import_hint)
        layout.addStretch(1)
        return page

    def _build_export_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.chk_export_light_bg = QCheckBox("Always export plot images with a light (white) background")
        self.chk_export_light_bg.setToolTip(
            "When Dark Mode is enabled, temporarily render exported PNG/SVG figures on a white background."
        )
        layout.addWidget(self.chk_export_light_bg)

        form = QFormLayout()
        form.setSpacing(8)

        self.combo_png_scale = QComboBox()
        for label, scale in _PNG_SCALE_OPTIONS:
            self.combo_png_scale.addItem(label, scale)
        self.combo_png_scale.setToolTip("Resolution multiplier for exported PNG plot images.")
        form.addRow("PNG export scale:", self.combo_png_scale)

        self.combo_dat_angle = QComboBox()
        for label, unit in _DAT_ANGLE_OPTIONS:
            self.combo_dat_angle.addItem(label, unit)
        self.combo_dat_angle.setToolTip("Default X-axis unit when exporting pySAred .dat files.")
        form.addRow("Default .dat angle:", self.combo_dat_angle)

        layout.addLayout(form)

        self.chk_include_resolution = QCheckBox("Include resolution σ column in pySAred .dat exports by default")
        self.chk_include_resolution.setToolTip(
            "Applied as the default for newly loaded scans (existing scans keep their own reduction settings)."
        )
        layout.addWidget(self.chk_include_resolution)

        dir_form = QFormLayout()
        dir_form.setSpacing(8)
        dir_row = QHBoxLayout()
        dir_row.setContentsMargins(0, 0, 0, 0)
        dir_row.setSpacing(4)
        self.edit_export_dir = QLineEdit()
        self.edit_export_dir.setPlaceholderText("Default save dialog folder")
        self.edit_export_dir.setAccessibleName("Default export folder")
        dir_row.addWidget(self.edit_export_dir, 1)

        self.btn_browse_export_dir = QPushButton("Browse…")
        self.btn_browse_export_dir.setAccessibleName("Browse for default export folder")
        self.btn_browse_export_dir.clicked.connect(self._browse_export_dir)
        dir_row.addWidget(self.btn_browse_export_dir)

        self.btn_clear_export_dir = QPushButton("Clear")
        self.btn_clear_export_dir.setAccessibleName("Clear default export folder")
        self.btn_clear_export_dir.clicked.connect(self.edit_export_dir.clear)
        dir_row.addWidget(self.btn_clear_export_dir)

        dir_form.addRow("Default export folder:", dir_row)
        layout.addLayout(dir_form)

        self._lbl_export_hint = QLabel(
            "All exports remain guarded so original measurement files can never be overwritten."
        )
        self._lbl_export_hint.setWordWrap(True)
        layout.addWidget(self._lbl_export_hint)
        layout.addStretch(1)
        return page

    def _apply_theme_styles(self) -> None:
        is_dark = bool(getattr(self._window, "is_dark_mode", False))
        set_semantic_role(self.lbl_restart_hint, "warning", is_dark=is_dark)
        for lbl in (self._lbl_appearance_hint, self._lbl_import_hint, self._lbl_export_hint):
            set_semantic_role(lbl, "muted", is_dark=is_dark)
        refresh_combo_popups(self)

    def _on_auto_refresh_toggled(self, checked: bool) -> None:
        self.combo_refresh_interval.setEnabled(checked)

    def _update_restart_hint(self) -> None:
        selected = self.combo_ui_scale.currentData() or "auto"
        changed = str(selected) != self._initial_scale
        self.lbl_restart_hint.setText("UI scale factor changed — restart pySAview to apply the new scaling.")
        self.lbl_restart_hint.setVisible(changed)

    def _browse_export_dir(self) -> None:
        start_path = None
        for raw in (
            self.edit_export_dir.text().strip(),
            getattr(self._window, "last_export_directory", ""),
            getattr(self._window, "last_load_directory", ""),
        ):
            start_path = _existing_directory(raw)
            if start_path is not None:
                break
        start = str(start_path) if start_path is not None else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Select Default Export Folder",
            start,
            QFileDialog.Option.ShowDirsOnly,
        )
        if chosen:
            self.edit_export_dir.setText(str(Path(chosen).resolve()))

    def _load_from_window(self) -> None:
        win = self._window
        idx_theme = self.combo_theme.findData(bool(win.is_dark_mode))
        self.combo_theme.setCurrentIndex(max(0, idx_theme))

        self.spin_ui_font.setValue(int(getattr(win, "ui_font_size", DEFAULT_UI_FONT_SIZE)))

        scale = str(getattr(win, "ui_scale_factor", "auto"))
        idx_scale = self.combo_ui_scale.findData(scale)
        self.combo_ui_scale.setCurrentIndex(max(0, idx_scale))

        plot_pt = int(round(win.view_charts.spin_axis_font_size.value()))
        self.spin_plot_font.setValue(max(6, min(32, plot_pt or DEFAULT_PLOT_FONT_SIZE)))

        self.chk_remember_window.setChecked(bool(getattr(win, "remember_window_size", True)))

        auto_on = bool(getattr(win, "auto_refresh_enabled", False))
        self.chk_auto_refresh.setChecked(auto_on)
        self.combo_refresh_interval.setEnabled(auto_on)
        interval = int(getattr(win, "auto_refresh_interval_s", DEFAULT_AUTO_REFRESH_INTERVAL_S))
        idx_int = self.combo_refresh_interval.findData(interval)
        if idx_int < 0:
            self.combo_refresh_interval.addItem(f"Every {interval} seconds", interval)
            idx_int = self.combo_refresh_interval.count() - 1
        self.combo_refresh_interval.setCurrentIndex(idx_int)

        exp: ExportPreferences = getattr(win, "export_prefs", ExportPreferences())
        self.chk_export_light_bg.setChecked(bool(exp.light_background))
        idx_png = self.combo_png_scale.findData(int(exp.png_scale))
        self.combo_png_scale.setCurrentIndex(max(0, idx_png))
        dat_unit = str(win.view_charts.combo_dat_angle.currentData() or exp.dat_angle_unit or "Qz")
        idx_dat = self.combo_dat_angle.findData(dat_unit)
        self.combo_dat_angle.setCurrentIndex(max(0, idx_dat))
        self.chk_include_resolution.setChecked(bool(exp.include_resolution))
        self.edit_export_dir.setText(str(exp.export_directory or ""))

        self._update_restart_hint()

    def apply_to_window(self) -> None:
        """Apply dialog values to ``MainWindow`` immediately and persist to ``QSettings``."""
        win = self._window
        want_dark = bool(self.combo_theme.currentData())
        win.ui_font_size = int(self.spin_ui_font.value())
        win.ui_scale_factor = str(self.combo_ui_scale.currentData() or "auto")
        win.plot_font_size = int(self.spin_plot_font.value())
        win.remember_window_size = bool(self.chk_remember_window.isChecked())
        win.auto_refresh_enabled = bool(self.chk_auto_refresh.isChecked())
        win.auto_refresh_interval_s = int(self.combo_refresh_interval.currentData() or DEFAULT_AUTO_REFRESH_INTERVAL_S)
        prev_export_dir = str(getattr(win.export_prefs, "export_directory", "") or "").strip()
        new_export_dir = self.edit_export_dir.text().strip()
        win.export_prefs = ExportPreferences(
            light_background=bool(self.chk_export_light_bg.isChecked()),
            png_scale=int(self.combo_png_scale.currentData() or 1),
            dat_angle_unit=str(self.combo_dat_angle.currentData() or "Qz"),
            include_resolution=bool(self.chk_include_resolution.isChecked()),
            export_directory=new_export_dir,
        )
        if new_export_dir != prev_export_dir:
            win.last_export_directory = ""
            set_last_export_directory("")

        if win.act_dark_mode.isChecked() != want_dark:
            win.act_dark_mode.setChecked(want_dark)
        win._apply_user_preferences(save=True)
        self._apply_theme_styles()
        self._update_restart_hint()

    def _on_ok_clicked(self) -> None:
        self.apply_to_window()
        self.accept()

    def _on_reset_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset Preferences",
            "Reset all preferences (theme, font sizes, scaling, auto-refresh, and export defaults) to factory defaults?\n\n"
            "Loaded scans and scan ROIs will not be affected.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        reset_preferences(self._window)
        self._load_from_window()
        self._apply_theme_styles()
