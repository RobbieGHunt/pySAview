"""Main Window for SuperADAM NeXus Explorer with Lucide icons and sleek modern tabs."""

from __future__ import annotations

import copy
from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QSize, Qt, QSettings, QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QDragEnterEvent, QDropEvent, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QProgressDialog,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QWidget,
)

from pySAview.core.import_folder import (
    FileSnapshot,
    FolderRefreshPlan,
    normalize_path_key,
    plan_folder_refresh,
    stat_file,
)
from pySAview.core.nexus_reader import NexusReader
from pySAview.core.models import ScanData, ScanMetadata, ScanVariable
from pySAview.core.roi_record import ROIRecord
from pySAview.core.pysared_reader import (
    group_input_paths,
    is_nexus_path,
    is_supported_scan_path,
    load_pysared_scan,
    merge_reduced_scans,
)
from pySAview.ui.file_loading import FileLoadThread, warm_scipy_special_async
from pySAview.ui import icons
from pySAview.ui.plot_tools import ExportPreferences, set_export_preferences
from pySAview.ui.preferences import (
    DEFAULT_AUTO_REFRESH_INTERVAL_S,
    capture_control_values,
    restore_preferences,
    save_preferences,
)
from pySAview.ui.detector_view import DetectorView
from pySAview.ui.file_structure_view import FileStructureView
from pySAview.ui.metadata_view import MetadataView
from pySAview.ui.off_specular_view import OffSpecularView
from pySAview.ui.scan_plot_view import ScanPlotView
from pySAview.ui.session_files_view import SessionFilesView
from pySAview.ui.theme import (
    DEFAULT_PLOT_FONT_SIZE,
    DEFAULT_UI_FONT_SIZE,
    build_theme,
)
from pySAview.ui.wheel_guard import install_wheel_focus_guard


class MainWindow(QMainWindow):
    """Primary application window housing all NeXus explorer tabs."""

    def __init__(self, parent: QWidget | None = None, *, settings=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("pySAview")
        self.resize(1300, 860)
        self.setAcceptDrops(True)

        self._load_jobs = {}
        self._load_token = 0
        self._load_dialog = None
        self._closing = False
        self._warmup_scheduled = False
        self.loaded_readers: dict[str, NexusReader] = {}
        self.loaded_scans: dict[str, Any] = {}
        self.active_file_path: Path | None = None
        self.import_directory: Path | None = None
        self._file_snapshots: dict[str, FileSnapshot] = {}
        self.is_dark_mode: bool = False
        self.ui_font_size: int = DEFAULT_UI_FONT_SIZE
        self.ui_scale_factor: str = "auto"
        self.plot_font_size: int = DEFAULT_PLOT_FONT_SIZE
        self.remember_window_size: bool = True
        self.auto_refresh_enabled: bool = False
        self.auto_refresh_interval_s: int = DEFAULT_AUTO_REFRESH_INTERVAL_S
        self.export_prefs: ExportPreferences = ExportPreferences()

        self._auto_refresh_timer = QTimer(self)
        self._auto_refresh_timer.timeout.connect(self._on_auto_refresh_tick)

        self.settings = settings if settings is not None else QSettings("ILL SuperADAM", "pySAview")
        self.last_load_directory = str(Path.home())
        self._init_ui()
        install_wheel_focus_guard(self)
        self._default_control_values = capture_control_values(self)
        self._apply_app_theme()
        restore_preferences(self)

    @property
    def current_file_path(self) -> Path | None:
        return self.active_file_path

    @current_file_path.setter
    def current_file_path(self, val: Path | None) -> None:
        self.active_file_path = val

    def _init_ui(self) -> None:
        # Central Horizontal Splitter: Session Files Sidebar on Left, Tabbed Views on Right
        self.session_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.session_splitter.setChildrenCollapsible(True)
        self.session_splitter.setMinimumSize(0, 0)
        self.session_splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setCentralWidget(self.session_splitter)

        self.session_files_view = SessionFilesView()
        self.session_splitter.addWidget(self.session_files_view)

        self.tabs = QTabWidget()
        self.tabs.setMinimumSize(0, 0)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setUsesScrollButtons(True)
        self.tabs.tabBar().setMinimumWidth(0)
        self.session_splitter.addWidget(self.tabs)
        self.session_splitter.setStretchFactor(0, 1)
        self.session_splitter.setStretchFactor(1, 4)
        self.session_splitter.setSizes([280, 1020])

        self.view_hierarchy = FileStructureView()
        self.view_charts = ScanPlotView()
        self.view_detector = DetectorView()
        self.view_offspec = OffSpecularView()
        self.view_metadata = MetadataView()
        # Image/data exports from any tab must refuse every loaded measurement file.
        for view in (self.view_hierarchy, self.view_detector, self.view_offspec):
            view.session_source_paths = self._loaded_source_paths
        self.view_charts.reader_provider = self.loaded_readers.get

        self.tabs.addTab(self.view_hierarchy, "File Hierarchy")
        self.tabs.addTab(self.view_charts, "Scan Charts")
        self.tabs.addTab(self.view_detector, "Detector Image")
        self.tabs.addTab(self.view_offspec, "2D Map")
        self.tabs.addTab(self.view_metadata, "Metadata & Motors")

        # Connect session files view signals
        self.session_files_view.active_file_changed.connect(lambda k: self.set_active_file(Path(k)))
        self.session_files_view.overlay_selection_changed.connect(self.view_charts.set_overlay_keys)
        self.session_files_view.open_requested.connect(self._on_action_open)
        self.session_files_view.add_requested.connect(self._on_action_add)
        self.session_files_view.close_requested.connect(self.close_active_file)
        self.session_files_view.set_import_folder_requested.connect(self._on_action_set_import_folder)
        self.session_files_view.refresh_import_folder_requested.connect(self.refresh_import_directory)
        self.session_files_view.clear_import_folder_requested.connect(self.clear_import_directory)

        # Connect interactive ROI, background ROI, and curvature synchronization signals
        self.view_detector.roi_applied.connect(self._on_detector_roi_applied)
        self.view_detector.bkg_roi_changed.connect(self._on_detector_bkg_roi_changed)
        self.view_offspec.curvature_changed.connect(self._on_offspec_curvature_changed)
        self.view_charts.curvature_changed.connect(self._on_charts_curvature_changed)
        self.view_charts.background_toggled.connect(self._on_charts_background_toggled)
        self.view_charts.jump_to_detector_requested.connect(lambda: self.tabs.setCurrentWidget(self.view_detector))
        self.view_charts.jump_to_offspec_requested.connect(lambda: self.tabs.setCurrentWidget(self.view_offspec))
        self.view_charts.spin_axis_font_size.valueChanged.connect(self._on_chart_axis_font_changed)
        self.view_charts.combo_dat_angle.currentIndexChanged.connect(self._on_chart_dat_angle_changed)

        # Menu Bar & Actions
        self._create_actions_and_menus()

        # Tool Bar
        self._create_toolbar()

        # Status Bar
        self.status_bar = QStatusBar()
        self.status_bar.setMinimumWidth(0)
        self.status_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready. Open NeXus (.nxs) or pySAred reduced (.dat / summary .txt) files to begin.")

    def _create_actions_and_menus(self) -> None:
        menubar = self.menuBar()

        # File Menu
        menu_file = menubar.addMenu("&File")

        self.act_open = QAction("&Open / Add File(s)…", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setToolTip("Open and add scan or reduced file(s) to the current session")
        self.act_open.triggered.connect(self._on_action_open)
        menu_file.addAction(self.act_open)

        menu_file.addSeparator()

        self.act_set_import_dir = QAction("Set &Import Folder…", self)
        self.act_set_import_dir.setShortcut(QKeySequence("Ctrl+Shift+I"))
        self.act_set_import_dir.setToolTip(
            "Set a folder as the import directory and import all supported scan files in it"
        )
        self.act_set_import_dir.triggered.connect(self._on_action_set_import_folder)
        menu_file.addAction(self.act_set_import_dir)

        self.act_refresh_import_dir = QAction("Re&fresh Import Folder", self)
        self.act_refresh_import_dir.setShortcut(QKeySequence("Shift+F5"))
        self.act_refresh_import_dir.setToolTip(
            "Check import folder for new, resized, modified, or removed files"
        )
        self.act_refresh_import_dir.setEnabled(False)
        self.act_refresh_import_dir.triggered.connect(lambda _checked=False: self.refresh_import_directory())
        menu_file.addAction(self.act_refresh_import_dir)

        self.act_clear_import_dir = QAction("C&lear Import Folder", self)
        self.act_clear_import_dir.setToolTip(
            "Stop tracking the current import folder (keeps loaded scans)"
        )
        self.act_clear_import_dir.setEnabled(False)
        self.act_clear_import_dir.triggered.connect(lambda _checked=False: self.clear_import_directory())
        menu_file.addAction(self.act_clear_import_dir)

        menu_file.addSeparator()

        self.act_open_example = QAction("Open &Example Scans (5572 & 5594)", self)
        self.act_open_example.setShortcut(QKeySequence("Ctrl+E"))
        self.act_open_example.setToolTip("Load bundled example NeXus scans (005572 & 005594) for quick testing")
        self.act_open_example.triggered.connect(self._on_action_open_example)
        menu_file.addAction(self.act_open_example)

        self.act_open_example_reduced = QAction("Open Example pySAred &Reduced Scan (5560)", self)
        self.act_open_example_reduced.triggered.connect(self._on_action_open_example_reduced)
        menu_file.addAction(self.act_open_example_reduced)

        menu_file.addSeparator()

        self.act_close_file = QAction("&Unload Active File", self)
        self.act_close_file.setShortcut(QKeySequence.StandardKey.Close)
        self.act_close_file.setToolTip("Unload the active scan from the session")
        self.act_close_file.triggered.connect(self.close_active_file)
        menu_file.addAction(self.act_close_file)

        self.act_unload_all = QAction("Unload &All Files", self)
        self.act_unload_all.setToolTip("Unload every scan from the current session")
        self.act_unload_all.triggered.connect(lambda _checked=False: self.unload_all_files())
        menu_file.addAction(self.act_unload_all)

        self.act_reload = QAction("&Reload Active File", self)
        self.act_reload.setShortcut(QKeySequence.StandardKey.Refresh)
        self.act_reload.setToolTip("Reload the active scan from disk (F5)")
        self.act_reload.triggered.connect(self._on_action_reload)
        menu_file.addAction(self.act_reload)

        menu_file.addSeparator()
        self._create_export_menu(menu_file)
        menu_file.addSeparator()

        self.act_preferences = QAction("&Preferences…", self)
        self.act_preferences.setShortcut(QKeySequence("Ctrl+,"))
        self.act_preferences.setToolTip("Configure theme, font sizes, UI scaling, auto-refresh, and export defaults (Ctrl+,)")
        self.act_preferences.triggered.connect(lambda _checked=False: self.open_preferences_dialog())
        menu_file.addAction(self.act_preferences)

        menu_file.addSeparator()

        self.act_exit = QAction("E&xit", self)
        self.act_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_exit.triggered.connect(self.close)
        menu_file.addAction(self.act_exit)

        # View Menu
        menu_view = menubar.addMenu("&View")

        self.act_toggle_sidebar = QAction("&Toggle Sidebar", self)
        self.act_toggle_sidebar.setShortcut(QKeySequence("Ctrl+B"))
        self.act_toggle_sidebar.setToolTip("Minimize or expand the session files sidebar to free up horizontal space (Ctrl+B)")
        self.act_toggle_sidebar.triggered.connect(self.session_files_view.toggle_minimized)
        menu_view.addAction(self.act_toggle_sidebar)

        menu_view.addSeparator()

        self.act_dark_mode = QAction("&Dark Mode", self)
        self.act_dark_mode.setCheckable(True)
        self.act_dark_mode.setChecked(self.is_dark_mode)
        self.act_dark_mode.setShortcut(QKeySequence("Ctrl+D"))
        self.act_dark_mode.toggled.connect(self._toggle_dark_mode)
        menu_view.addAction(self.act_dark_mode)

        menu_view.addSeparator()

        act_tab0 = QAction("File Hierarchy Tab", self)
        act_tab0.setShortcut(QKeySequence("Ctrl+1"))
        act_tab0.triggered.connect(lambda: self.tabs.setCurrentIndex(0))
        menu_view.addAction(act_tab0)

        act_tab1 = QAction("Scan Charts Tab", self)
        act_tab1.setShortcut(QKeySequence("Ctrl+2"))
        act_tab1.triggered.connect(lambda: self.tabs.setCurrentIndex(1))
        menu_view.addAction(act_tab1)

        act_tab2 = QAction("Detector Image Tab", self)
        act_tab2.setShortcut(QKeySequence("Ctrl+3"))
        act_tab2.triggered.connect(lambda: self.tabs.setCurrentIndex(2))
        menu_view.addAction(act_tab2)

        act_tab3 = QAction("2D Map Tab", self)
        act_tab3.setShortcut(QKeySequence("Ctrl+4"))
        act_tab3.triggered.connect(lambda: self.tabs.setCurrentIndex(3))
        menu_view.addAction(act_tab3)

        act_tab4 = QAction("Metadata Tab", self)
        act_tab4.setShortcut(QKeySequence("Ctrl+5"))
        act_tab4.triggered.connect(lambda: self.tabs.setCurrentIndex(4))
        menu_view.addAction(act_tab4)

        # Help Menu
        menu_help = menubar.addMenu("&Help")
        act_about = QAction("&About pySAview", self)
        act_about.setIcon(icons.get_icon("info", is_dark=self.is_dark_mode))
        act_about.triggered.connect(self._show_about)
        menu_help.addAction(act_about)

    def _loaded_source_paths(self) -> list[str]:
        paths: list[str] = []
        for key, scan in self.loaded_scans.items():
            for p in [str(key), *scan.all_source_paths()]:
                if p and p not in paths:
                    paths.append(p)
        return paths

    def _create_export_menu(self, menu_file) -> None:
        """File ▸ Export: derived data and figures, always written to separate files."""
        self.menu_export = menu_file.addMenu("&Export")
        self.menu_export.setIcon(icons.get_icon("download", is_dark=self.is_dark_mode))

        self.act_export_refl_data = QAction("&Reflectivity Data (tab-delimited)…", self)
        self.act_export_refl_data.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.act_export_refl_data.setToolTip("Plotted Scan Charts curves with each scan's ROI, normalization and intervals")
        self.act_export_refl_data.triggered.connect(lambda: self.view_charts.export_data())
        self.act_export_pysared_dat = QAction("&pySAred Reflectivity (.dat)…", self)
        self.act_export_pysared_dat.setToolTip("Space-delimited 3- or 4-column pySAred 1.5.3 .dat file(s) (angle  I  dI  [Resolution])")
        self.act_export_pysared_dat.triggered.connect(lambda: self.view_charts.export_pysared_dat())
        self.act_export_refl_image = QAction("Reflectivity &Plot Image (PNG/SVG)…", self)
        self.act_export_refl_image.triggered.connect(lambda: self.view_charts.export_image())
        self.act_export_offspec_data = QAction("&Off-Specular Map Data (tab-delimited)…", self)
        self.act_export_offspec_data.setToolTip("The active scan's map in the current axes, spin and normalization")
        self.act_export_offspec_data.triggered.connect(lambda: self._export_offspec(image=False))
        self.act_export_offspec_image = QAction("Off-Specular &Map Image (PNG/SVG)…", self)
        self.act_export_offspec_image.triggered.connect(lambda: self._export_offspec(image=True))

        self.menu_export.addAction(self.act_export_refl_data)
        self.menu_export.addAction(self.act_export_pysared_dat)
        self.menu_export.addAction(self.act_export_refl_image)
        self.menu_export.addSeparator()
        self.menu_export.addAction(self.act_export_offspec_data)
        self.menu_export.addAction(self.act_export_offspec_image)
        self.menu_export.setToolTipsVisible(True)
        self.menu_export.aboutToShow.connect(self._update_export_actions)
        # Disabled states are only a hint while the menu is open; shortcuts stay live
        # and each export explains when there is nothing to save.
        self.menu_export.aboutToHide.connect(lambda: [a.setEnabled(True) for a in self.menu_export.actions()])

    def _update_export_actions(self) -> None:
        has_curves = self.view_charts.has_export_data()
        scan = self.view_offspec.scan_data
        has_detector = bool(scan is not None and scan.has_detector_2d)
        for action in (self.act_export_refl_data, self.act_export_pysared_dat, self.act_export_refl_image):
            action.setEnabled(has_curves)
        for action in (self.act_export_offspec_data, self.act_export_offspec_image):
            action.setEnabled(has_detector)

    def _export_offspec(self, image: bool) -> None:
        view = self.view_offspec
        if not view.has_export_data():
            scan = view.scan_data
            if scan is None or not scan.has_detector_2d:
                QMessageBox.information(self, "No Data", "The active file has no 2D detector data to map.")
                return
            # The map is computed when its tab is shown; open it so the user sees what will be exported.
            self.tabs.setCurrentWidget(view)
            QMessageBox.information(self, "Off-Specular Map", "The off-specular map is being computed. "
                                    "Choose the export again once the map is shown.")
            return
        view.export_image() if image else view.export_data()

    def _create_toolbar(self) -> None:
        toolbar = QToolBar("Main Controls")
        self.main_toolbar = toolbar
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMinimumSize(0, 0)
        toolbar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.addToolBar(toolbar)

        lbl_active = QLabel(" Active File: ")
        toolbar.addWidget(lbl_active)

        self.combo_active_file = QComboBox()
        self.combo_active_file.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_active_file.setMinimumContentsLength(6)
        self.combo_active_file.setMinimumWidth(0)
        self.combo_active_file.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo_active_file.currentIndexChanged.connect(self._on_active_file_combo_changed)
        toolbar.addWidget(self.combo_active_file)

        toolbar.addAction(self.act_reload)
        toolbar.addSeparator()
        toolbar.addAction(self.act_open_example)
        toolbar.addSeparator()
        toolbar.addAction(self.act_dark_mode)

    def _apply_app_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            theme_qss = build_theme(self.is_dark_mode, self.ui_font_size)
            if app.styleSheet() != theme_qss:
                app.setStyleSheet(theme_qss)

        # Tab vector icons
        is_d = self.is_dark_mode
        self.tabs.setTabIcon(0, icons.get_icon("folder_tree", is_dark=is_d))
        self.tabs.setTabIcon(1, icons.get_icon("chart", is_dark=is_d))
        self.tabs.setTabIcon(2, icons.get_icon("scan", is_dark=is_d))
        self.tabs.setTabIcon(3, icons.get_icon("grid", is_dark=is_d))
        self.tabs.setTabIcon(4, icons.get_icon("sliders", is_dark=is_d))

        # Action vector icons
        self.act_toggle_sidebar.setIcon(icons.get_icon("panel_left", is_dark=is_d))
        self.act_open.setIcon(icons.get_icon("file_plus", is_dark=is_d))
        self.act_set_import_dir.setIcon(icons.get_icon("folder", is_dark=is_d))
        self.act_refresh_import_dir.setIcon(icons.get_icon("refresh_cw", is_dark=is_d))
        self.act_clear_import_dir.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_open_example.setIcon(icons.get_icon("sparkles", is_dark=is_d))
        self.act_open_example_reduced.setIcon(icons.get_icon("sparkles", is_dark=is_d))
        self.act_close_file.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_unload_all.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_reload.setIcon(icons.get_icon("rotate_cw", is_dark=is_d))
        self.act_preferences.setIcon(icons.get_icon("sliders", is_dark=is_d))
        self.menu_export.setIcon(icons.get_icon("download", is_dark=is_d))
        dark_icon_name = "sun" if is_d else "moon"
        self.act_dark_mode.setIcon(icons.get_icon(dark_icon_name, is_dark=is_d))

        self.session_files_view.set_theme(is_d)
        self.view_hierarchy.set_theme(is_d)
        self.view_charts.set_theme(is_d)
        self.view_detector.set_theme(is_d)
        self.view_offspec.set_theme(is_d)

    def _on_chart_axis_font_changed(self, value: float) -> None:
        self.plot_font_size = max(6, min(32, int(round(value))))
        self._apply_plot_font_size(update_chart_spin=False)

    def _on_chart_dat_angle_changed(self, _index: int) -> None:
        unit = self.view_charts.combo_dat_angle.currentData()
        if unit in ("Qz", "Degrees", "Radians"):
            self.export_prefs.dat_angle_unit = str(unit)
            set_export_preferences(self.export_prefs)

    def _apply_plot_font_size(self, *, update_chart_spin: bool = True) -> None:
        size = max(6, min(32, int(round(self.plot_font_size))))
        self.plot_font_size = size
        if update_chart_spin and int(round(self.view_charts.spin_axis_font_size.value())) != size:
            self.view_charts.spin_axis_font_size.blockSignals(True)
            self.view_charts.spin_axis_font_size.setValue(size)
            self.view_charts.spin_axis_font_size.blockSignals(False)
            self.view_charts._apply_chart_display()
        self.view_detector.set_plot_font_size(size)
        self.view_offspec.set_plot_font_size(size)
        self.view_hierarchy.set_plot_font_size(size)

    def _update_auto_refresh_timer(self) -> None:
        interval_s = max(5, int(self.auto_refresh_interval_s))
        self.auto_refresh_interval_s = interval_s
        should_run = bool(
            self.auto_refresh_enabled
            and self.import_directory is not None
            and not self._closing
        )
        if should_run:
            self._auto_refresh_timer.start(interval_s * 1000)
        else:
            self._auto_refresh_timer.stop()
        self.session_files_view.set_auto_refresh_status(self.auto_refresh_enabled, interval_s)

    def _on_auto_refresh_tick(self) -> None:
        if self._closing or self.import_directory is None or self._load_jobs:
            return
        if not self.import_directory.is_dir():
            return
        self.refresh_import_directory(quiet_if_unchanged=True)

    def _apply_user_preferences(self, *, save: bool = True) -> None:
        """Apply theme, UI font size, plot font size, export defaults, and auto-refresh timer."""
        self._apply_app_theme()
        self._apply_plot_font_size(update_chart_spin=True)

        # Sync export defaults globally and with Scan Charts export controls
        set_export_preferences(self.export_prefs)
        idx = self.view_charts.combo_dat_angle.findData(self.export_prefs.dat_angle_unit)
        if idx >= 0 and self.view_charts.combo_dat_angle.currentIndex() != idx:
            self.view_charts.combo_dat_angle.blockSignals(True)
            self.view_charts.combo_dat_angle.setCurrentIndex(idx)
            self.view_charts.combo_dat_angle.blockSignals(False)
        if not self.loaded_scans:
            self.view_charts.chk_include_resolution.blockSignals(True)
            self.view_charts.chk_include_resolution.setChecked(bool(self.export_prefs.include_resolution))
            self.view_charts.chk_include_resolution.blockSignals(False)

        self._update_auto_refresh_timer()
        if save:
            save_preferences(self)

    def open_preferences_dialog(self) -> None:
        """Show the modal File ▸ Preferences… dialog."""
        from pySAview.ui.preferences_dialog import PreferencesDialog

        dlg = PreferencesDialog(self, self)
        dlg.exec()

    def _toggle_dark_mode(self, checked: bool) -> None:
        self.is_dark_mode = checked
        self._apply_app_theme()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._warmup_scheduled:
            self._warmup_scheduled = True
            QTimer.singleShot(50, self._warm_stats_if_visible)

    def _warm_stats_if_visible(self) -> None:
        if not self._closing and self.isVisible():
            warm_scipy_special_async()

    _OPEN_FILE_FILTER = (
        "SuperADAM Files (*.nxs *.h5 *.hdf5 *.dat *_Data_reduction_summary.txt);;"
        "NeXus / HDF5 Files (*.nxs *.h5 *.hdf5);;"
        "pySAred Reduced Data (*.dat *_Data_reduction_summary.txt);;"
        "All Files (*.*)"
    )

    def _on_action_open(self) -> None:
        warm_scipy_special_async()
        start_dir = self.last_load_directory if Path(self.last_load_directory).is_dir() else str(Path.home())
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open / Add Scan or Reduced Reflectivity File(s)",
            start_dir,
            self._OPEN_FILE_FILTER,
        )
        if file_paths:
            self.last_load_directory = str(Path(file_paths[0]).resolve().parent)
            # Opening individual or multi-selected files appends by default without unloading existing scans.
            self.start_load_files([Path(p) for p in file_paths], clear_existing=False)

    def _on_action_add(self) -> None:
        """Backward-compatible alias: Open now appends selected files by default."""
        self._on_action_open()

    def unload_all_files(self) -> None:
        """Unload every scan from the current session."""
        self.cancel_loading()
        self._clear_workspace()
        self._update_file_combo()
        self.setWindowTitle("pySAview")
        self.status_bar.showMessage("Unloaded all scans.")

    def _on_action_open_example(self) -> None:
        # Locate example_data/005572.nxs and 005594.nxs
        from pySAview.core.paths import example_data_dir

        example_dir = example_data_dir()
        if not example_dir.exists():
            example_dir = Path("pySAview/example_data")

        files_to_load = []
        for name in ("005572.nxs", "005594.nxs"):
            p = example_dir / name
            if p.exists():
                files_to_load.append(p)

        if files_to_load:
            self.start_load_files(files_to_load, clear_existing=False)
        else:
            QMessageBox.warning(self, "Example Not Found", f"Could not find example scans in {example_dir}")

    def _on_action_open_example_reduced(self) -> None:
        from pySAview.core.paths import example_data_dir

        example_dir = example_data_dir()
        if not example_dir.exists():
            example_dir = Path("pySAview/example_data")

        summary = example_dir / "005560_SFM_Data_reduction_summary.txt"
        if summary.exists():
            self.start_load_files([summary], clear_existing=False)
            return
        dats = [
            p for p in (example_dir / "005560_uu () SFM.dat", example_dir / "005560_dd () SFM.dat")
            if p.exists()
        ]
        if dats:
            self.start_load_files(dats, clear_existing=False)
        else:
            QMessageBox.warning(
                self, "Example Not Found", f"Could not find example pySAred reduced scan in {example_dir}"
            )

    def _update_import_folder_ui(self) -> None:
        has_dir = self.import_directory is not None
        self.act_refresh_import_dir.setEnabled(has_dir)
        self.act_clear_import_dir.setEnabled(has_dir)
        self.session_files_view.set_import_folder(self.import_directory)
        self._update_auto_refresh_timer()

    def _on_action_set_import_folder(self) -> None:
        warm_scipy_special_async()
        if self.import_directory is not None and self.import_directory.is_dir():
            start_dir = str(self.import_directory)
        elif Path(self.last_load_directory).is_dir():
            start_dir = self.last_load_directory
        else:
            start_dir = str(Path.home())
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Import Directory",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if folder:
            self.set_import_directory(Path(folder))

    def set_import_directory(
        self,
        folder: Path | str,
        *,
        clear_existing: bool = True,
        sync: bool = False,
    ) -> bool:
        """Set ``folder`` as the active import directory and import all supported scans in it."""
        target = Path(folder).resolve()
        if not target.is_dir():
            QMessageBox.warning(self, "Import Folder Error", f"Folder does not exist:\n{target}")
            return False

        same_folder = (
            self.import_directory is not None
            and normalize_path_key(self.import_directory) == normalize_path_key(target)
        )
        self.import_directory = target
        self.last_load_directory = str(target)
        self._update_import_folder_ui()

        if same_folder and self.loaded_scans:
            self.refresh_import_directory(sync=sync)
            return True

        self.cancel_loading()
        if clear_existing:
            self._clear_workspace()

        return self.refresh_import_directory(sync=sync, initial_import=True) is not None

    def clear_import_directory(self) -> None:
        """Stop tracking the current import directory while keeping loaded scans."""
        if self.import_directory is None:
            return
        old_name = self.import_directory.name or str(self.import_directory)
        self.import_directory = None
        self._update_import_folder_ui()
        self.status_bar.showMessage(f"Cleared import folder ({old_name}). Loaded scans have been retained.")

    @staticmethod
    def _format_refresh_status(folder_label: str, plan: FolderRefreshPlan, *, errors: int = 0) -> str:
        parts: list[str] = []
        if plan.new_count:
            parts.append(f"+{plan.new_count} new")
        if plan.updated_count:
            parts.append(f"{plan.updated_count} updated")
        if plan.removed_count:
            parts.append(f"{plan.removed_count} removed")
        if plan.unchanged_count:
            parts.append(f"{plan.unchanged_count} unchanged")
        if errors:
            parts.append(f"{errors} failed")
        detail = ", ".join(parts) if parts else "no changes"
        return f"Refreshed {folder_label}: {detail}."

    def refresh_import_directory(
        self,
        *,
        sync: bool = False,
        initial_import: bool = False,
        quiet_if_unchanged: bool = False,
    ) -> FolderRefreshPlan | None:
        """Check the import directory for new, resized/modified, or removed files and update."""
        if self.import_directory is None:
            if not quiet_if_unchanged:
                self.status_bar.showMessage("No import folder is set. Choose 'Set Folder…' first.")
            return None
        if not self.import_directory.is_dir():
            if not quiet_if_unchanged:
                QMessageBox.warning(
                    self,
                    "Import Folder Unavailable",
                    f"The import directory is no longer accessible:\n{self.import_directory}",
                )
            return None

        self.cancel_loading()
        plan = plan_folder_refresh(self.import_directory, self.loaded_scans, self._file_snapshots)
        folder_label = self.import_directory.name or str(self.import_directory)

        if not plan.has_changes:
            if not quiet_if_unchanged:
                if initial_import and plan.unchanged_count == 0:
                    self.status_bar.showMessage(
                        f"Import folder set: {folder_label} (0 supported scan files found — click Refresh when files arrive)."
                    )
                else:
                    n = plan.unchanged_count
                    self.status_bar.showMessage(
                        f"Import folder up to date: {folder_label} ({n} scan{'s' if n != 1 else ''} unchanged)."
                    )
            return plan

        if plan.removed_scan_keys:
            self._remove_loaded_keys(plan.removed_scan_keys)

        if not plan.to_load:
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()
            self.status_bar.showMessage(self._format_refresh_status(folder_label, plan, errors=0))
            return plan

        # Release cached HDF5 handles before re-opening changed scans so libhdf5 drops stale metadata.
        for key in plan.changed_scan_keys:
            self._release_reader_for_reload(key)

        refresh_context = {
            "folder_label": folder_label,
            "plan": plan,
            "initial_import": initial_import,
            "reloaded_keys": list(plan.changed_scan_keys),
        }

        if sync:
            self._load_refresh_sync(plan.to_load, refresh_context)
        else:
            self.start_load_files(
                plan.to_load,
                clear_existing=False,
                replace_reduced=True,
                refresh_context=refresh_context,
            )
        return plan

    def _on_action_reload(self) -> None:
        if not self.active_file_path:
            return
        key = str(self.active_file_path)
        scan = self.loaded_scans.get(key)
        if scan is not None and scan.is_reduced and scan.reduced_info is not None:
            reload_paths = [
                Path(c.source_path)
                for c in scan.reduced_info.channels.values()
                if Path(c.source_path).exists()
            ]
            if scan.reduced_info.summary_path and Path(scan.reduced_info.summary_path).exists():
                reload_paths.append(Path(scan.reduced_info.summary_path))
            if reload_paths:
                self.start_load_files(reload_paths, replace_reduced=True)
                return
        if self.active_file_path.exists():
            self._release_reader_for_reload(key)
            self.start_load_files(
                [self.active_file_path],
                replace_reduced=True,
                reloaded_keys=[key],
            )

    def _find_all_existing_reduced_keys(self, scan: ScanData) -> list[str]:
        if not (scan.is_reduced and scan.reduced_info is not None):
            return []
        gkey = scan.reduced_info.group_key
        sum_norm = (
            normalize_path_key(scan.reduced_info.summary_path)
            if scan.reduced_info.summary_path
            else ""
        )
        inc_norms = {normalize_path_key(p) for p in scan.all_source_paths()}
        matches: list[str] = []
        for existing_key, existing in self.loaded_scans.items():
            if not (existing.is_reduced and existing.reduced_info is not None):
                continue
            ex_sum_norm = (
                normalize_path_key(existing.reduced_info.summary_path)
                if existing.reduced_info.summary_path
                else ""
            )
            if sum_norm and ex_sum_norm and sum_norm == ex_sum_norm:
                matches.append(existing_key)
                continue
            ex_norms = {normalize_path_key(p) for p in existing.all_source_paths()}
            if inc_norms & ex_norms:
                matches.append(existing_key)
                continue
            if gkey is not None and existing.reduced_info.group_key == gkey:
                # Only match when both carry polarized channel(s) from the same scan
                inc_pols = {c.channel for c in scan.reduced_info.channels.values() if c.channel}
                ex_pols = {c.channel for c in existing.reduced_info.channels.values() if c.channel}
                if inc_pols and ex_pols:
                    matches.append(existing_key)
        return matches

    def _find_existing_reduced_key(self, scan: ScanData) -> str | None:
        matches = self._find_all_existing_reduced_keys(scan)
        return matches[0] if matches else None

    def _find_existing_nexus_key(self, file_path: Path | str) -> str | None:
        norm = normalize_path_key(file_path)
        for existing_key, existing in self.loaded_scans.items():
            if not existing.is_reduced and existing_key and normalize_path_key(existing_key) == norm:
                return existing_key
        return None

    def _resolve_loaded_key(self, path: Path | str) -> str | None:
        target = str(Path(path).resolve())
        if target in self.loaded_scans:
            return target
        target_norm = normalize_path_key(target)
        for key, scan in self.loaded_scans.items():
            if key and normalize_path_key(key) == target_norm:
                return key
            if any(normalize_path_key(p) == target_norm for p in scan.all_source_paths()):
                return key
        return None

    def _release_reader_for_reload(self, key: str) -> None:
        """Close cached read-only HDF5 handles for ``key`` so libhdf5 drops stale metadata."""
        if getattr(self.view_offspec, "_jobs", None):
            self.view_offspec.shutdown()
        reader = self.loaded_readers.pop(key, None)
        if reader is not None:
            if self.view_hierarchy.reader is reader:
                self.view_hierarchy.close()
            if self.view_detector.reader is reader:
                self.view_detector._play_timer.stop()
                self.view_detector.reader = None
            try:
                reader.close()
            except Exception:
                pass

    def _recover_unreloaded_readers(self, keys: list[str], accepted: list[Path]) -> None:
        """If a reload failed or was cancelled, clear its snapshot so the next Refresh retries."""
        accepted_norms = {normalize_path_key(p) for p in accepted}
        for key in keys:
            if normalize_path_key(key) in accepted_norms:
                continue
            scan = self.loaded_scans.get(key)
            if scan is None:
                continue
            for p in scan.all_source_paths():
                self._file_snapshots.pop(normalize_path_key(p), None)
            if not scan.is_reduced and key not in self.loaded_readers and Path(key).is_file():
                try:
                    self.loaded_readers[key] = NexusReader(key)
                except Exception:
                    pass

    @staticmethod
    def _set_scan_roi_counts(scan: ScanData, counts: np.ndarray) -> None:
        existing = scan.variables.get("ROI_Counts")
        if existing is not None:
            existing.data = np.asarray(counts, dtype=float)
        else:
            scan.variables["ROI_Counts"] = ScanVariable(
                index=len(scan.variables),
                name="ROI_Counts",
                label="User ROI",
                unit="counts",
                property="Integrated ROI",
                axis=0,
                is_scanned=False,
                data=np.asarray(counts, dtype=float),
            )

    def _preserve_scan_state_on_reload(
        self,
        old_scan: ScanData,
        new_scan: ScanData,
        reader: NexusReader | None,
    ) -> None:
        """Carry over this scan's own in-memory reduction/ROI settings after a disk refresh.

        Never copies state from another scan and always preserves the fresh on-disk ``detector_roi``.
        """
        if old_scan.is_reduced or new_scan.is_reduced:
            return

        new_scan.angle_calibration = copy.deepcopy(old_scan.angle_calibration)
        new_scan.reduction_params = copy.deepcopy(old_scan.reduction_params)
        new_scan.roi_y_map_cache = None
        new_scan.roi_y_map_bounds = None
        new_scan.working_bkg_counts = None

        if not new_scan.has_detector_2d or new_scan.detector_shape is None or reader is None:
            return

        old_record = old_scan.working_roi_record
        if old_record is not None and old_record.mode == "tracked":
            try:
                old_record.validate_scan(new_scan.detector_shape, new_scan.file_path)
            except ValueError:
                return
            counts = reader.compute_per_frame_scan_roi(list(old_record.bounds))
            if counts is not None:
                new_scan.working_roi_record = old_record
                new_scan.working_detector_roi = old_scan.working_detector_roi
                self._set_scan_roi_counts(new_scan, counts)
            return

        if old_scan.working_detector_roi is not None:
            roi = tuple(old_scan.working_detector_roi)
            if old_record is not None and old_record.mode == "fixed":
                try:
                    old_record.validate_scan(new_scan.detector_shape, new_scan.file_path)
                except ValueError:
                    return
                new_scan.working_roi_record = ROIRecord(
                    mode="fixed",
                    detector_shape=old_record.detector_shape,
                    frame_count=int(new_scan.detector_shape[0]),
                    bounds=old_record.bounds,
                    source_path=str(new_scan.file_path),
                )
            counts = reader.compute_full_scan_roi(roi)
            if counts is not None:
                new_scan.working_detector_roi = roi
                self._set_scan_roi_counts(new_scan, counts)

    def _record_scan_snapshots(
        self,
        scan: ScanData,
        read_snapshots: Mapping[str, FileSnapshot] | None = None,
    ) -> None:
        for p in scan.all_source_paths():
            nk = normalize_path_key(p)
            snap = (read_snapshots or {}).get(nk) or stat_file(p)
            if snap is not None:
                self._file_snapshots[nk] = snap

    def _commit_parsed_scan(
        self,
        scan: ScanData,
        *,
        reader: NexusReader | None,
        replace_reduced: bool,
        make_active: bool,
        read_snapshots: Mapping[str, FileSnapshot] | None = None,
    ) -> tuple[str, bool, bool]:
        """Insert or update ``scan`` in session maps and UI views.

        Returns ``(key, was_existing, was_active)``.
        """
        extra_old_keys: list[str] = []
        if scan.is_reduced:
            matches = self._find_all_existing_reduced_keys(scan)
            old_key = matches[0] if matches else None
            if replace_reduced and len(matches) > 1:
                extra_old_keys = matches[1:]
        else:
            old_key = self._find_existing_nexus_key(scan.file_path)

        was_existing = old_key is not None
        old_scan = self.loaded_scans[old_key] if old_key is not None else None
        if was_existing and old_key is not None:
            prev_checked = self.session_files_view.get_check_state(old_key)
            is_checked = True if prev_checked is None else prev_checked
            was_active = (
                self.active_file_path is not None
                and normalize_path_key(self.active_file_path) == normalize_path_key(old_key)
            )
            for ek in extra_old_keys:
                if (
                    self.active_file_path is not None
                    and normalize_path_key(self.active_file_path) == normalize_path_key(ek)
                ):
                    was_active = True
        else:
            is_checked = True
            was_active = False

        if scan.is_reduced and old_scan is not None and not replace_reduced:
            scan = merge_reduced_scans(old_scan, scan)
            key = old_key
        elif scan.is_reduced:
            key = scan.file_path
            if old_scan is not None:
                for p in old_scan.all_source_paths():
                    self._file_snapshots.pop(normalize_path_key(p), None)
            for ek in extra_old_keys:
                extra_scan = self.loaded_scans.pop(ek, None)
                if extra_scan is not None:
                    for p in extra_scan.all_source_paths():
                        self._file_snapshots.pop(normalize_path_key(p), None)
                self.view_charts.remove_scan(ek)
                self.session_files_view.blockSignals(True)
                try:
                    self.session_files_view.remove_file(ek)
                finally:
                    self.session_files_view.blockSignals(False)
            if old_key is not None and old_key != key:
                self.loaded_scans.pop(old_key, None)
        else:
            key = scan.file_path
            if old_scan is not None:
                self._preserve_scan_state_on_reload(old_scan, scan, reader)
            else:
                scan.reduction_params.include_resolution = bool(self.export_prefs.include_resolution)
            if old_key is not None and old_key != key:
                self._release_reader_for_reload(old_key)
                self.loaded_scans.pop(old_key, None)
            previous = self.loaded_readers.get(key)
            if previous is not None and previous is not reader:
                if self.view_hierarchy.reader is previous:
                    self.view_hierarchy.close()
                if self.view_detector.reader is previous:
                    self.view_detector._play_timer.stop()
                    self.view_detector.reader = None
                try:
                    previous.close()
                except Exception:
                    pass
            if reader is not None:
                self.loaded_readers[key] = reader
            elif key in self.loaded_readers:
                del self.loaded_readers[key]

        self.loaded_scans[key] = scan
        self._record_scan_snapshots(scan, read_snapshots=read_snapshots)

        if was_existing and old_key is not None and old_key != key:
            self.view_charts.remove_scan(old_key)
        self.view_charts.add_scan(scan, make_checked=is_checked, make_active=make_active or was_active)

        self.session_files_view.blockSignals(True)
        try:
            if was_existing and old_key is not None and old_key != key:
                self.session_files_view.replace_file(old_key, scan, is_checked=is_checked, make_active=False)
            else:
                self.session_files_view.add_file(scan, is_checked=is_checked, make_active=False)
        finally:
            self.session_files_view.blockSignals(False)

        if was_active and old_key != key:
            self.active_file_path = Path(key)

        return key, was_existing, was_active

    def _remove_loaded_keys(self, keys: list[str]) -> bool:
        """Remove one or more loaded scans cleanly; returns True if the active scan was removed."""
        if not keys:
            return False
        active_removed = False
        active_norm = normalize_path_key(self.active_file_path) if self.active_file_path else None
        for key in keys:
            if active_norm is not None and normalize_path_key(key) == active_norm:
                active_removed = True
            scan = self.loaded_scans.pop(key, None)
            if scan is not None:
                for p in scan.all_source_paths():
                    self._file_snapshots.pop(normalize_path_key(p), None)
            self._release_reader_for_reload(key)
            self.view_charts.remove_scan(key)
            self.session_files_view.blockSignals(True)
            try:
                self.session_files_view.remove_file(key)
            finally:
                self.session_files_view.blockSignals(False)

        self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())
        self._update_file_combo()
        if active_removed:
            if self.loaded_scans:
                next_key = next(iter(self.loaded_scans.keys()))
                self.set_active_file(Path(next_key))
            else:
                self.active_file_path = None
                self.view_hierarchy.clear_view()
                self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
                self.view_detector._current_frame_data = None
                self.view_detector.img_item.clear()
                self.view_offspec.set_data(None)
                self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))
                self.view_charts.set_active_scan(None)
                self.setWindowTitle("pySAview")
        return active_removed

    def _load_refresh_sync(self, paths: list[Path], refresh_context: dict[str, Any]) -> None:
        """Synchronously parse and commit incremental refresh paths."""
        prev_defer = getattr(self.view_charts, "_defer_plot", False)
        self.view_charts._defer_plot = True
        accepted: list[Path] = []
        errors: list[tuple[str, str]] = []
        refreshed_active_key: Path | None = None
        had_active = self.active_file_path is not None
        try:
            for kind, payload in group_input_paths(paths, local_summary_only=True):
                read_snaps: dict[str, FileSnapshot] = {}
                reader = None
                try:
                    if kind == "reduced":
                        for dp in payload.dat_paths:
                            s = stat_file(dp)
                            if s is not None:
                                read_snaps[normalize_path_key(dp)] = s
                        if payload.summary_path is not None:
                            s = stat_file(payload.summary_path)
                            if s is not None:
                                read_snaps[normalize_path_key(payload.summary_path)] = s
                        scan = load_pysared_scan(
                            payload.dat_paths,
                            summary_path=payload.summary_path,
                            opened_via_summary=payload.opened_via_summary,
                        )
                    else:
                        target = Path(payload).resolve()
                        s = stat_file(target)
                        if s is not None:
                            read_snaps[normalize_path_key(target)] = s
                        reader = NexusReader(target)
                        scan = reader.parse_scan()

                    key, _was_existing, was_active = self._commit_parsed_scan(
                        scan,
                        reader=reader,
                        replace_reduced=True,
                        make_active=(not had_active and not accepted),
                        read_snapshots=read_snaps,
                    )
                    accepted.append(Path(key))
                    if was_active:
                        refreshed_active_key = Path(key)
                except Exception as exc:
                    if reader is not None and reader not in self.loaded_readers.values():
                        reader.close()
                    label = (
                        str(payload.summary_path or (payload.dat_paths[0] if payload.dat_paths else "reduced data"))
                        if kind == "reduced"
                        else str(payload)
                    )
                    errors.append((label, str(exc)))
        finally:
            self.view_charts._defer_plot = prev_defer

        self._recover_unreloaded_readers(refresh_context.get("reloaded_keys", []), accepted)
        if getattr(self.view_charts, "_has_explicit_overlay_keys", False):
            self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())
        self._update_file_combo()

        if refreshed_active_key is not None and str(refreshed_active_key) in self.loaded_scans:
            self.set_active_file(refreshed_active_key)
        elif accepted and (self.active_file_path is None or refresh_context.get("initial_import")):
            if self.tabs.currentIndex() == 0:
                self.tabs.setCurrentIndex(1)
            self.set_active_file(accepted[0])

        if not prev_defer:
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()

        plan: FolderRefreshPlan = refresh_context["plan"]
        folder_label: str = refresh_context["folder_label"]
        self.status_bar.showMessage(self._format_refresh_status(folder_label, plan, errors=len(errors)))
        if errors:
            message = QMessageBox(self)
            message.setWindowTitle("Some scans could not be loaded")
            message.setIcon(QMessageBox.Icon.Warning)
            message.setText(f"{len(errors)} file(s) failed. Successfully loaded scans have been retained.")
            message.setDetailedText("\n\n".join(f"{path}: {error}" for path, error in errors))
            message.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            message.show()

    def cancel_loading(self, token=None) -> None:
        job = self._load_jobs.get(self._load_token if token is None else token)
        if job is not None:
            job.cancelled.set()
            self.status_bar.showMessage("Cancelling load; completed files will be retained.")

    def start_load_files(
        self,
        paths,
        clear_existing=False,
        *,
        replace_reduced: bool = False,
        refresh_context: dict[str, Any] | None = None,
        reloaded_keys: list[str] | None = None,
    ) -> None:
        """Start a cancellable batch; all view updates remain on the GUI thread."""
        if self._closing or not paths:
            return
        self.cancel_loading()
        if self._load_dialog is not None:
            self._load_dialog.close()
            self._load_dialog.deleteLater()
        self._load_token += 1
        token = self._load_token
        # Deduplicate while preserving the user's load order.
        paths = list(dict.fromkeys(Path(p).resolve() for p in paths))
        job = FileLoadThread(token, paths, self, local_summary_only=bool(refresh_context))
        job.clear_existing = clear_existing
        job.replace_reduced = replace_reduced
        job.refresh_context = refresh_context
        job.reloaded_keys = list(
            reloaded_keys
            if reloaded_keys is not None
            else (refresh_context.get("reloaded_keys", []) if refresh_context else [])
        )
        job.accepted = []
        job.initial_active = self.active_file_path
        job.refreshed_active_key = None
        self._load_jobs[token] = job
        self.view_charts._defer_plot = True
        dialog = self._load_dialog = QProgressDialog("Preparing files…", "Cancel", 0, max(1, len(job.specs)), self)
        dialog.setWindowTitle("Refreshing import folder" if refresh_context else "Loading scans")
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(lambda: self.cancel_loading(token))
        dialog.show()
        job.parsed.connect(self._on_scan_parsed)
        job.progress.connect(self._on_load_progress)
        job.finished.connect(self._on_load_finished)
        job.start()

    @pyqtSlot(int, int, str)
    def _on_load_progress(self, token, completed, filename):
        if token != self._load_token or self._closing or self._load_dialog is None:
            return
        job = self._load_jobs.get(token)
        if job is None or job.cancelled.is_set():
            return
        self._load_dialog.setValue(completed)
        self._load_dialog.setLabelText(f"{completed}/{self._load_dialog.maximum()} files processed" + (f" — {filename}" if filename else ""))

    def _clear_workspace(self):
        self.view_detector._play_timer.stop()
        self.view_hierarchy.close()
        if getattr(self.view_offspec, "_jobs", None):
            self.view_offspec.shutdown()
        for reader in self.loaded_readers.values():
            reader.close()
        self.loaded_readers.clear()
        self.loaded_scans.clear()
        self._file_snapshots.clear()
        self.active_file_path = None
        self.session_files_view.clear_all()
        self.view_charts.clear_scans()
        self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
        self.view_detector._current_frame_data = None
        self.view_detector.img_item.clear()
        self.view_offspec.set_data(None)
        self.view_hierarchy.clear_view()
        self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))

    @pyqtSlot(int, object)
    def _on_scan_parsed(self, token, scan):
        job = self._load_jobs.get(token)
        if self._closing or token != self._load_token or job is None or job.cancelled.is_set():
            return
        reader = None
        try:
            if not scan.is_reduced:
                # A separate read-only handle is owned exclusively by the GUI.
                reader = NexusReader(scan.file_path)
            if job.clear_existing and not job.accepted:
                self._clear_workspace()

            is_folder_refresh = bool(job.refresh_context) and not job.refresh_context.get("initial_import", False)
            key, was_existing, was_active = self._commit_parsed_scan(
                scan,
                reader=reader,
                replace_reduced=bool(getattr(job, "replace_reduced", False)),
                make_active=(not job.accepted and not is_folder_refresh),
                read_snapshots=getattr(job, "read_snapshots", None),
            )
            job.accepted.append(Path(key))
            self.last_load_directory = str(Path(key).parent)
            if was_active:
                job.refreshed_active_key = Path(key)
        except Exception as error:
            if reader is not None and reader not in self.loaded_readers.values():
                reader.close()
            job.errors.append((scan.file_path, str(error)))

    @pyqtSlot()
    def _on_load_finished(self):
        job = self.sender()
        self._load_jobs.pop(job.token, None)
        if self._closing:
            job.deleteLater()
            if not self._load_jobs:
                QTimer.singleShot(0, self.close)
            return
        if job.token == self._load_token:
            if self._load_dialog is not None:
                self._load_dialog.close()
                self._load_dialog.deleteLater()
                self._load_dialog = None
            self.view_charts._defer_plot = False
            self._recover_unreloaded_readers(getattr(job, "reloaded_keys", []), job.accepted)
            if getattr(self.view_charts, "_has_explicit_overlay_keys", False):
                self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())
            self._update_file_combo()
            job.accepted = [path for path in job.accepted if str(path) in self.loaded_scans]
            refresh_ctx = getattr(job, "refresh_context", None)
            refreshed_active = getattr(job, "refreshed_active_key", None)
            if refresh_ctx is not None:
                if refreshed_active is not None and str(refreshed_active) in self.loaded_scans:
                    self.set_active_file(refreshed_active)
                elif job.accepted and (self.active_file_path is None or refresh_ctx.get("initial_import")):
                    if self.tabs.currentIndex() == 0:
                        self.tabs.setCurrentIndex(1)
                    self.set_active_file(job.accepted[0])
            elif job.accepted:
                self.tabs.setCurrentIndex(1)
                if refreshed_active is not None and str(refreshed_active) in self.loaded_scans:
                    self.set_active_file(refreshed_active)
                elif self.active_file_path is None or self.active_file_path == job.initial_active:
                    self.set_active_file(job.accepted[0])
                elif self.active_file_path in job.accepted:
                    self.set_active_file(self.active_file_path)
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()
            if refresh_ctx is not None and not job.cancelled.is_set():
                self.status_bar.showMessage(
                    self._format_refresh_status(
                        refresh_ctx["folder_label"],
                        refresh_ctx["plan"],
                        errors=len(job.errors),
                    )
                )
            else:
                state = "Cancelled" if job.cancelled.is_set() else "Finished"
                self.status_bar.showMessage(f"{state}: {len(job.accepted)} files loaded, {len(job.errors)} failed.")
            if job.errors:
                message = QMessageBox(self)
                message.setWindowTitle("Some scans could not be loaded")
                message.setIcon(QMessageBox.Icon.Warning)
                message.setText(f"{len(job.errors)} file(s) failed. Successfully loaded scans have been retained.")
                message.setDetailedText("\n\n".join(f"{path}: {error}" for path, error in job.errors))
                message.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                message.show()
        job.deleteLater()

    def _register_loaded_scan(
        self,
        scan_data: ScanData,
        *,
        reader: NexusReader | None,
        make_active: bool,
        replace_reduced: bool = False,
        read_snapshots: Mapping[str, FileSnapshot] | None = None,
    ) -> Path:
        prev_defer = getattr(self.view_charts, "_defer_plot", False)
        self.view_charts._defer_plot = True
        try:
            key, was_existing, was_active = self._commit_parsed_scan(
                scan_data,
                reader=reader,
                replace_reduced=replace_reduced,
                make_active=make_active,
                read_snapshots=read_snapshots,
            )
            target = Path(key)

            if getattr(self.view_charts, "_has_explicit_overlay_keys", False):
                self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())

            self._update_file_combo()

            if self.tabs.currentIndex() == 0 and self.loaded_scans[key].variables:
                self.tabs.setCurrentIndex(1)

            if make_active or self.active_file_path is None or (was_existing and was_active):
                self.set_active_file(target)
        finally:
            self.view_charts._defer_plot = prev_defer

        if not prev_defer:
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()

        self.last_load_directory = str(target.parent)
        return target

    def load_file(self, path: Path | str, make_active: bool = True) -> bool:
        """Load and parse a single NeXus or pySAred reduced file into the session."""
        target = Path(path).resolve()
        if not target.exists():
            QMessageBox.critical(self, "File Error", f"File does not exist:\n{target}")
            return False

        try:
            specs = group_input_paths([target])
            kind, payload = specs[0]
            read_snaps: dict[str, FileSnapshot] = {}
            if kind == "reduced":
                for dp in payload.dat_paths:
                    s = stat_file(dp)
                    if s is not None:
                        read_snaps[normalize_path_key(dp)] = s
                if payload.summary_path is not None:
                    s = stat_file(payload.summary_path)
                    if s is not None:
                        read_snaps[normalize_path_key(payload.summary_path)] = s
                scan_data = load_pysared_scan(
                    payload.dat_paths,
                    summary_path=payload.summary_path,
                    opened_via_summary=payload.opened_via_summary,
                )
                self._register_loaded_scan(
                    scan_data, reader=None, make_active=make_active, read_snapshots=read_snaps
                )
            else:
                existing_key = self._find_existing_nexus_key(target)
                if existing_key is not None:
                    self._release_reader_for_reload(existing_key)
                s = stat_file(target)
                if s is not None:
                    read_snaps[normalize_path_key(target)] = s
                reader = NexusReader(target)
                try:
                    scan_data = reader.parse_scan()
                except Exception:
                    reader.close()
                    raise
                self._register_loaded_scan(
                    scan_data, reader=reader, make_active=make_active, read_snapshots=read_snaps
                )
            return True
        except Exception as e:
            QMessageBox.critical(self, "Error Loading File", f"Failed to load file:\n{target.name}\n\n{e}")
            return False

    def load_files(self, paths: list[Path | str], clear_existing: bool = False) -> None:
        """Load multiple NeXus or pySAred reduced files into the session (grouping sibling spin channels)."""
        if not paths:
            return

        prev_defer = getattr(self.view_charts, "_defer_plot", False)
        self.view_charts._defer_plot = True
        first_loaded: Path | None = None
        try:
            if clear_existing:
                self._clear_workspace()
            for kind, payload in group_input_paths(paths):
                if kind == "reduced":
                    try:
                        read_snaps: dict[str, FileSnapshot] = {}
                        for dp in payload.dat_paths:
                            s = stat_file(dp)
                            if s is not None:
                                read_snaps[normalize_path_key(dp)] = s
                        if payload.summary_path is not None:
                            s = stat_file(payload.summary_path)
                            if s is not None:
                                read_snaps[normalize_path_key(payload.summary_path)] = s
                        scan_data = load_pysared_scan(
                            payload.dat_paths,
                            summary_path=payload.summary_path,
                            opened_via_summary=payload.opened_via_summary,
                        )
                        loaded_path = self._register_loaded_scan(
                            scan_data,
                            reader=None,
                            make_active=(first_loaded is None),
                            read_snapshots=read_snaps,
                        )
                        if first_loaded is None:
                            first_loaded = loaded_path
                    except Exception as e:
                        label = str(payload.summary_path or (payload.dat_paths[0] if payload.dat_paths else "reduced data"))
                        QMessageBox.critical(self, "Error Loading File", f"Failed to load file:\n{Path(label).name}\n\n{e}")
                else:
                    target = Path(payload).resolve()
                    if self.load_file(target, make_active=(first_loaded is None)):
                        if first_loaded is None:
                            first_loaded = target
        finally:
            self.view_charts._defer_plot = prev_defer

        if not prev_defer:
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()

    def set_active_file(self, path: Path | str) -> None:
        """Set the active file for hierarchy, 2D detector, and metadata inspection."""
        key = self._resolve_loaded_key(path)
        if key is None:
            return

        target = Path(key)
        scan_data = self.loaded_scans[key]
        reader = self.loaded_readers.get(key)
        if not scan_data.is_reduced and reader is None:
            return

        self.active_file_path = target

        # Update views
        if scan_data.is_reduced:
            self.view_hierarchy.set_reduced_scan(scan_data)
        else:
            self.view_hierarchy.set_reader(reader, owned=False)
        self.view_charts.set_active_scan(scan_data)
        self.view_detector.set_data(reader, scan_data)
        self.view_offspec.set_data(scan_data)
        self.view_metadata.set_data(scan_data)

        # Update session files sidebar active selection
        self.session_files_view.set_active_key(key, emit_signal=False)

        # Update combo selection without triggering recursive signal
        self.combo_active_file.blockSignals(True)
        idx = self.combo_active_file.findData(key)
        if idx >= 0:
            self.combo_active_file.setCurrentIndex(idx)
        self.combo_active_file.blockSignals(False)

        # Update window title and status bar
        display = scan_data.display_name or target.name
        n_steps = len(next(iter(scan_data.variables.values())).data) if scan_data.variables else 0
        run_str = f"#{scan_data.metadata.run_number}" if scan_data.metadata.run_number else ""
        n_total = len(self.loaded_scans)
        self.setWindowTitle(
            f"pySAview — {display} ({run_str}) [{n_total} file{'s' if n_total != 1 else ''} loaded]"
        )
        if scan_data.is_reduced and scan_data.reduced_info is not None:
            n_ch = len(scan_data.reduced_info.channels)
            self.status_bar.showMessage(
                f"Active: {display} (pySAred {scan_data.reduced_info.mode})  |  Run: {run_str}  |  "
                f"Points: {n_steps} ({n_ch} ch)  |  Total Loaded: {n_total}"
            )
        else:
            size_mb = (target.stat().st_size / (1024 * 1024)) if target.exists() else 0.0
            self.status_bar.showMessage(
                f"Active: {target.name} ({size_mb:.2f} MB)  |  Run: {run_str}  |  Steps: {n_steps}  |  Total Loaded: {n_total}"
            )

    def close_active_file(self) -> None:
        """Close the currently active file from the explorer session."""
        if self.active_file_path is None:
            return

        self.cancel_loading()
        key = str(self.active_file_path)
        self._release_reader_for_reload(key)

        closed_scan = self.loaded_scans.pop(key, None)
        if closed_scan is not None:
            for p in closed_scan.all_source_paths():
                self._file_snapshots.pop(normalize_path_key(p), None)

        self.view_charts.remove_scan(key)
        self.session_files_view.remove_file(key)
        self._update_file_combo()

        if self.loaded_scans:
            next_key = next(iter(self.loaded_scans.keys()))
            self.set_active_file(Path(next_key))
        else:
            self.active_file_path = None
            self.view_hierarchy.clear_view()
            self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
            self.view_detector._current_frame_data = None
            self.view_detector.img_item.clear()
            self.view_offspec.set_data(None)
            self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))
            self.view_charts.set_active_scan(None)
            self.setWindowTitle("pySAview")
            self.status_bar.showMessage("Ready. Open NeXus (.nxs) or pySAred reduced (.dat / summary .txt) files to begin.")

    def _update_file_combo(self) -> None:
        self.combo_active_file.blockSignals(True)
        self.combo_active_file.clear()
        for k, scan in self.loaded_scans.items():
            name = scan.display_name or Path(k).name
            run_str = f"#{scan.metadata.run_number}" if scan.metadata.run_number else ""
            sub_str = f" - {scan.metadata.subtitle}" if scan.metadata.subtitle else ""
            lbl = f"{name} ({run_str}{sub_str})" if run_str else f"{name}{sub_str}"
            self.combo_active_file.addItem(lbl, k)
            self.combo_active_file.setItemData(self.combo_active_file.count()-1, lbl, Qt.ItemDataRole.ToolTipRole)

        if self.active_file_path:
            idx = self.combo_active_file.findData(str(self.active_file_path))
            if idx >= 0:
                self.combo_active_file.setCurrentIndex(idx)
        self.combo_active_file.blockSignals(False)

    def _on_active_file_combo_changed(self, index: int) -> None:
        key = self.combo_active_file.itemData(index)
        if key:
            self.set_active_file(Path(key))

    def _on_detector_roi_applied(self, roi_counts: Any, roi_bounds: tuple[float, float, float, float]) -> None:
        """Update scan plot view when a new ROI is applied from detector view."""
        cur_path = str(self.active_file_path) if self.active_file_path else None
        self.view_charts.update_roi_counts(roi_counts, roi_bounds, file_path=cur_path)
        self.view_offspec.refresh_roi()
        x0, x1, y0, y1 = roi_bounds
        self.status_bar.showMessage(
            f"User ROI Applied to Scan Charts: X [{x0:.0f}..{x1:.0f}], Y [{y0:.0f}..{y1:.0f}]  |  Total ROI Counts: {np.sum(roi_counts):,.0f}"
        )

    def _on_detector_bkg_roi_changed(self, _file_path: str) -> None:
        """Sync background ROI edits from Detector Image into Scan Charts and 2D Map."""
        self.view_charts.refresh_reduction()
        self.view_offspec.refresh_reduction()

    def _on_offspec_curvature_changed(self, _file_path: str) -> None:
        """Sync curvature changes from 2D Map into Scan Charts."""
        self.view_charts.refresh_reduction()

    def _on_charts_curvature_changed(self, _file_path: str) -> None:
        """Sync curvature changes from Scan Charts into 2D Map."""
        self.view_offspec.refresh_reduction()

    def _on_charts_background_toggled(self, _file_path: str) -> None:
        """Sync background subtraction toggle from Scan Charts into Detector Image and 2D Map."""
        self.view_detector.sync_from_scan()
        self.view_offspec.refresh_reduction()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        local_paths = [Path(u.toLocalFile()) for u in urls if u.toLocalFile()]
        dirs = [p for p in local_paths if p.is_dir()]
        if len(dirs) == 1 and len(local_paths) == 1:
            self.set_import_directory(dirs[0])
            return
        valid_paths = [p for p in local_paths if p.is_file() and is_supported_scan_path(p)]
        if valid_paths:
            self.start_load_files(valid_paths, clear_existing=False)
        elif local_paths:
            self.status_bar.showMessage(
                "Unsupported drop target. Drop .nxs/.h5 scans, pySAred .dat/summary .txt files, or a single folder."
            )

    def closeEvent(self, event) -> None:
        self._auto_refresh_timer.stop()
        if self._load_jobs:
            self._closing = True
            for job in self._load_jobs.values():
                job.cancelled.set()
            if self._load_dialog is not None:
                self._load_dialog.close()
            self.status_bar.showMessage("Finishing the current file read before closing…")
            event.ignore()
            return
        save_preferences(self)
        self.view_offspec.shutdown()
        for reader in self.loaded_readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self.loaded_readers.clear()
        self.view_hierarchy.close()
        super().closeEvent(event)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About pySAview",
            "<h3>pySAview</h3>"
            "<p>A specialized GUI explorer for ILL SuperADAM polarized neutron reflectometry NeXus (.nxs) scan files.</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Multi-file loading and comparison overlay</li>"
            "<li>Aesthetic HDF5 hierarchy tree browser and dataset inspector with Lucide vector icons</li>"
            "<li>Scan charting with spin-state splitting (Flipper 0/1) and log scaling</li>"
            "<li>Poisson count error propagation and monitor rate normalization</li>"
            "<li>Q momentum transfer conversion with wavelength selection</li>"
            "<li>2D detector frame movie player (90° CW oriented) with interactive ROI overlay</li>"
            "<li>Off-specular map: detector frames integrated along Y versus X pixel and scan point</li>"
            "<li>Motor positions and sample environment dashboard</li>"
            "</ul>",
        )
