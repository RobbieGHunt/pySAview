"""Main Window for pySAview with Lucide icons and sleek modern tabs."""

from __future__ import annotations

import copy
from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QSize, Qt, QSettings, QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QDragEnterEvent, QDropEvent, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QProgressDialog,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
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
from pySAview.core.session_file import (
    SESSION_EXTENSION,
    is_session_path,
    load_session,
    save_session as write_session_file,
)
from pySAview.core.source_safety import is_session_extension, validate_output_path
from pySAview.ui.file_loading import FileLoadThread, warm_scipy_special_async
from pySAview.ui import icons
from pySAview.ui.flow_layout import refresh_combo_popups
from pySAview.ui.help_dialogs import QuickGuideDialog, ShortcutsDialog, show_about_dialog
from pySAview.ui.plot_tools import (
    ExportPreferences,
    _existing_directory,
    set_export_preferences,
)
from pySAview.ui.preferences import (
    DEFAULT_AUTO_REFRESH_INTERVAL_S,
    MAX_RECENT_PATHS,
    _sanitize_recent_paths,
    capture_control_values,
    restore_preferences,
    save_preferences,
)
from pySAview.ui.batch_export_dialog import BatchExportDialog
from pySAview.ui.detector_view import DetectorView
from pySAview.ui.file_structure_view import FileStructureView
from pySAview.ui.metadata_view import MetadataView
from pySAview.ui.off_specular_view import OffSpecularView
from pySAview.ui.scan_plot_view import ScanPlotView
from pySAview.ui.session_files_view import SessionFilesView
from pySAview.ui.welcome_view import WelcomeView
from pySAview.ui.theme import (
    DEFAULT_PLOT_FONT_SIZE,
    DEFAULT_UI_FONT_SIZE,
    build_theme,
)
from pySAview.ui.wheel_guard import install_wheel_focus_guard


class _TopLevelTabCycleFilter(QObject):
    """Intercept Ctrl+Tab / Ctrl+Shift+Tab on nested QTabWidgets so only top-level tabs switch."""

    def __init__(self, main_window: "MainWindow") -> None:
        super().__init__(main_window)
        self._window = main_window

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            mods = event.modifiers()
            if (mods & Qt.KeyboardModifier.ControlModifier) and not (
                mods & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)
            ):
                key = event.key()
                is_prev = key == Qt.Key.Key_Backtab or (
                    key == Qt.Key.Key_Tab and bool(mods & Qt.KeyboardModifier.ShiftModifier)
                )
                is_next = key == Qt.Key.Key_Tab and not bool(mods & Qt.KeyboardModifier.ShiftModifier)
                if is_prev or is_next:
                    if etype == QEvent.Type.ShortcutOverride:
                        # Let MainWindow's WindowShortcut handle Ctrl+Tab / Ctrl+Shift+Tab
                        # rather than letting a nested QTabWidget claim it.
                        event.ignore()
                        return True
                    event.accept()
                    self._window._cycle_top_level_tab(-1 if is_prev else 1)
                    return True
        return False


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
        self._active_scan_key: str | None = None
        self.current_session_path: Path | None = None
        self._session_dirty: bool = False
        self._suppress_dirty_tracking: bool = False
        self.recent_paths: list[str] = []
        self._quick_guide_dialog: QuickGuideDialog | None = None
        self._shortcuts_dialog: ShortcutsDialog | None = None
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
        self.last_export_directory: str = ""
        self.last_session_directory: str = ""
        self._init_ui()
        self._connect_session_view_dirty_signals()
        install_wheel_focus_guard(self)
        self._default_control_values = capture_control_values(self)
        self._apply_app_theme()
        self._suppress_dirty_tracking = True
        try:
            restore_preferences(self)
        finally:
            self._suppress_dirty_tracking = False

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

        self.workspace_stack = QStackedWidget()
        self.workspace_stack.setMinimumSize(0, 0)
        self.workspace_stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        self.welcome_view = WelcomeView()
        self.welcome_view.open_files_requested.connect(self._on_action_open)
        self.welcome_view.set_import_folder_requested.connect(self._on_action_set_import_folder)
        self.welcome_view.open_session_requested.connect(lambda: self.open_session_dialog())
        self.welcome_view.open_examples_requested.connect(self._on_action_open_example)
        self.welcome_view.open_recent_requested.connect(self._open_recent_path)
        self.welcome_view.quick_guide_requested.connect(self.show_quick_guide)
        self.welcome_view.shortcuts_requested.connect(self.show_shortcuts_dialog)

        self.tabs = QTabWidget()
        self.tabs.setMinimumSize(0, 0)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setUsesScrollButtons(True)
        self.tabs.tabBar().setMinimumWidth(0)

        self.workspace_stack.addWidget(self.welcome_view)
        self.workspace_stack.addWidget(self.tabs)
        self.workspace_stack.setCurrentWidget(self.welcome_view)
        self.session_splitter.addWidget(self.workspace_stack)
        self.session_splitter.setStretchFactor(0, 1)
        self.session_splitter.setStretchFactor(1, 4)
        self.session_splitter.setSizes([280, 1020])

        self.view_hierarchy = FileStructureView()
        self.view_charts = ScanPlotView()
        self.view_detector = DetectorView()
        self.view_offspec = OffSpecularView()
        self.view_metadata = MetadataView()
        # Image/data exports from any tab must refuse every loaded measurement file.
        for view in (self.view_hierarchy, self.view_detector, self.view_offspec, self.view_metadata):
            view.session_source_paths = self._loaded_source_paths
        self.view_charts.reader_provider = self.loaded_readers.get

        self.tabs.addTab(self.view_hierarchy, "File Hierarchy")
        self.tabs.addTab(self.view_charts, "Scan Charts")
        self.tabs.addTab(self.view_detector, "Detector Image")
        self.tabs.addTab(self.view_offspec, "2D Map")
        self.tabs.addTab(self.view_metadata, "Metadata & Motors")
        self._install_top_level_tab_shortcuts()

        # Connect session files view signals
        self.session_files_view.active_file_changed.connect(lambda k: self.set_active_file(k))
        self.session_files_view.overlay_selection_changed.connect(self._on_overlay_selection_changed)
        self.session_files_view.minimized_changed.connect(self._on_sidebar_minimized_changed)
        self.session_files_view.open_requested.connect(self._on_action_open)
        self.session_files_view.add_requested.connect(self._on_action_add)
        self.session_files_view.unload_requested.connect(self.unload_active_file)
        self.session_files_view.set_import_folder_requested.connect(self._on_action_set_import_folder)
        self.session_files_view.refresh_import_folder_requested.connect(self.refresh_import_directory)
        self.session_files_view.clear_import_folder_requested.connect(self.clear_import_directory)

        # Connect interactive ROI, background ROI, calibration, and curvature synchronization signals
        self.view_detector.roi_applied.connect(self._on_detector_roi_applied)
        self.view_detector.bkg_roi_changed.connect(self._on_detector_bkg_roi_changed)
        self.view_offspec.curvature_changed.connect(self._on_offspec_curvature_changed)
        self.view_offspec.calibration_changed.connect(self._on_offspec_calibration_changed)
        self.view_charts.curvature_changed.connect(self._on_charts_curvature_changed)
        self.view_charts.background_toggled.connect(self._on_charts_background_toggled)
        self.view_charts.reduction_params_changed.connect(self._on_charts_reduction_changed)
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
        menu_file.setToolTipsVisible(True)

        self.act_open = QAction("&Open / Add File(s)…", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setToolTip("Open and add scan or reduced file(s) to the current session")
        self.act_open.triggered.connect(self._on_action_open)
        menu_file.addAction(self.act_open)

        self.act_open_session = QAction("Open &Session…", self)
        self.act_open_session.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_session.setToolTip(
            "Open a self-contained .pysaview.h5 session file (Ctrl+Shift+O)"
        )
        self.act_open_session.triggered.connect(lambda _checked=False: self.open_session_dialog())
        menu_file.addAction(self.act_open_session)

        self.act_save_session = QAction("&Save Session", self)
        self.act_save_session.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save_session.setToolTip(
            "Save the current workspace to a self-contained .pysaview.h5 session file (Ctrl+S)"
        )
        self.act_save_session.triggered.connect(lambda _checked=False: self.save_session())
        menu_file.addAction(self.act_save_session)

        self.act_save_session_as = QAction("Save Session &As…", self)
        self.act_save_session_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_session_as.setToolTip(
            "Save the current workspace to a new self-contained .pysaview.h5 session file (Ctrl+Shift+S)"
        )
        self.act_save_session_as.triggered.connect(lambda _checked=False: self.save_session_as())
        menu_file.addAction(self.act_save_session_as)

        self.menu_recent = menu_file.addMenu("&Recent Files && Sessions")
        self.menu_recent.setToolTipsVisible(True)
        self._rebuild_recent_menu()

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
        self.act_open_example_reduced.setToolTip(
            "Load bundled example pySAred reduced scan (005560) for quick comparison"
        )
        self.act_open_example_reduced.triggered.connect(self._on_action_open_example_reduced)
        menu_file.addAction(self.act_open_example_reduced)

        menu_file.addSeparator()

        self.act_unload_file = QAction("&Unload Active File", self)
        close_keys = [QKeySequence("Ctrl+W"), *QKeySequence.keyBindings(QKeySequence.StandardKey.Close)]
        self.act_unload_file.setShortcuts(list(dict.fromkeys(close_keys)))
        self.act_unload_file.setToolTip("Unload the active scan from the session (Ctrl+W)")
        self.act_unload_file.triggered.connect(self.unload_active_file)
        menu_file.addAction(self.act_unload_file)
        # Backward-compatible alias for older code/tests referencing the former "Close" name.
        self.act_close_file = self.act_unload_file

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
        quit_keys = [QKeySequence("Ctrl+Q"), *QKeySequence.keyBindings(QKeySequence.StandardKey.Quit)]
        self.act_exit.setShortcuts(list(dict.fromkeys(quit_keys)))
        self.act_exit.setToolTip("Exit pySAview (Ctrl+Q)")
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
        act_tab0.triggered.connect(lambda: self._select_top_level_tab(0))
        menu_view.addAction(act_tab0)

        act_tab1 = QAction("Scan Charts Tab", self)
        act_tab1.setShortcut(QKeySequence("Ctrl+2"))
        act_tab1.triggered.connect(lambda: self._select_top_level_tab(1))
        menu_view.addAction(act_tab1)

        act_tab2 = QAction("Detector Image Tab", self)
        act_tab2.setShortcut(QKeySequence("Ctrl+3"))
        act_tab2.triggered.connect(lambda: self._select_top_level_tab(2))
        menu_view.addAction(act_tab2)

        act_tab3 = QAction("2D Map Tab", self)
        act_tab3.setShortcut(QKeySequence("Ctrl+4"))
        act_tab3.triggered.connect(lambda: self._select_top_level_tab(3))
        menu_view.addAction(act_tab3)

        act_tab4 = QAction("Metadata & Motors Tab", self)
        act_tab4.setShortcut(QKeySequence("Ctrl+5"))
        act_tab4.triggered.connect(lambda: self._select_top_level_tab(4))
        menu_view.addAction(act_tab4)

        menu_view.addSeparator()

        self.act_next_tab = QAction("Next Top-Level Tab", self)
        self.act_next_tab.setShortcut(QKeySequence("Ctrl+Tab"))
        self.act_next_tab.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_next_tab.triggered.connect(lambda _checked=False: self._cycle_top_level_tab(1))
        menu_view.addAction(self.act_next_tab)

        self.act_prev_tab = QAction("Previous Top-Level Tab", self)
        self.act_prev_tab.setShortcuts([QKeySequence("Ctrl+Shift+Tab"), QKeySequence("Ctrl+Backtab")])
        self.act_prev_tab.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_prev_tab.triggered.connect(lambda _checked=False: self._cycle_top_level_tab(-1))
        menu_view.addAction(self.act_prev_tab)

        # Help Menu
        menu_help = menubar.addMenu("&Help")
        menu_help.setToolTipsVisible(True)

        self.act_quick_guide = QAction("&Quick Guide…", self)
        self.act_quick_guide.setShortcut(QKeySequence.StandardKey.HelpContents)
        self.act_quick_guide.setToolTip(
            "Open the concise 1-page guide for getting each plot and running reductions (F1)"
        )
        self.act_quick_guide.triggered.connect(lambda _checked=False: self.show_quick_guide())
        menu_help.addAction(self.act_quick_guide)

        self.act_shortcuts = QAction("&Keyboard Shortcuts…", self)
        self.act_shortcuts.setShortcut(QKeySequence("F2"))
        self.act_shortcuts.setToolTip("View global, per-tab, and PyQtGraph plot shortcuts (F2)")
        self.act_shortcuts.triggered.connect(lambda _checked=False: self.show_shortcuts_dialog())
        menu_help.addAction(self.act_shortcuts)

        menu_help.addSeparator()

        self.act_about = QAction("&About pySAview", self)
        self.act_about.setIcon(icons.get_icon("info", is_dark=self.is_dark_mode))
        self.act_about.setToolTip("Show pySAview version, features, and repository documentation links")
        self.act_about.triggered.connect(self._show_about)
        menu_help.addAction(self.act_about)

    def _raw_measurement_source_paths(self) -> list[str]:
        """Return every raw measurement file path loaded in the current workspace."""
        paths: list[str] = []
        for scan in self.loaded_scans.values():
            for p in scan.all_source_paths():
                if p and p not in paths:
                    paths.append(p)
        return paths

    def _install_top_level_tab_shortcuts(self) -> None:
        """Ensure Ctrl+Tab / Ctrl+Shift+Tab always cycles the top-level tabs, never nested sub-tabs."""
        self._tab_cycle_filter = _TopLevelTabCycleFilter(self)
        for nested_tabs in self.tabs.findChildren(QTabWidget):
            nested_tabs.installEventFilter(self._tab_cycle_filter)
        self.tabs.installEventFilter(self._tab_cycle_filter)
        self.installEventFilter(self._tab_cycle_filter)

    def _select_top_level_tab(self, index: int) -> None:
        if hasattr(self, "workspace_stack") and self.workspace_stack.currentWidget() is not self.tabs:
            return
        if 0 <= index < self.tabs.count():
            self.tabs.setCurrentIndex(index)

    def _cycle_top_level_tab(self, delta: int) -> None:
        if hasattr(self, "workspace_stack") and self.workspace_stack.currentWidget() is not self.tabs:
            return
        count = self.tabs.count()
        if count <= 1:
            return
        self.tabs.setCurrentIndex((self.tabs.currentIndex() + delta) % count)

    def _loaded_source_paths(self) -> list[str]:
        paths: list[str] = []
        for key, scan in self.loaded_scans.items():
            for p in [str(key), *scan.all_source_paths()]:
                if p and p not in paths:
                    paths.append(p)
        if self.current_session_path is not None:
            sp = str(self.current_session_path)
            if sp not in paths:
                paths.append(sp)
        return paths

    def _create_export_menu(self, menu_file) -> None:
        """File ▸ Export: derived data and figures, always written to separate files."""
        self.menu_export = menu_file.addMenu("&Export")
        self.menu_export.setIcon(icons.get_icon("download", is_dark=self.is_dark_mode))

        self.act_batch_export = QAction("Export &All (Batch Export Checked Scans)…", self)
        self.act_batch_export.setShortcut(QKeySequence("Ctrl+Shift+B"))
        self.act_batch_export.setToolTip(
            "Batch export checked scans to a folder (pySAred .dat, TSV tables, PNG/SVG charts, 2D maps, metadata, and ROIs) (Ctrl+Shift+B)"
        )
        self.act_batch_export.triggered.connect(lambda _checked=False: self.open_batch_export_dialog())

        self.act_export_refl_data = QAction("&Reflectivity Data (tab-delimited)…", self)
        self.act_export_refl_data.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.act_export_refl_data.setToolTip("Plotted Scan Charts curves with each scan's ROI, normalization and intervals")
        self.act_export_refl_data.triggered.connect(lambda: self.view_charts.export_data())
        self.act_export_pysared_dat = QAction("&pySAred Reflectivity (.dat)…", self)
        self.act_export_pysared_dat.setToolTip("Space-delimited 3- or 4-column pySAred 1.5.3 .dat file(s) (angle  I  dI  [Resolution])")
        self.act_export_pysared_dat.triggered.connect(lambda: self.view_charts.export_pysared_dat())
        self.act_export_refl_image = QAction("Reflectivity &Plot Image (PNG/SVG)…", self)
        self.act_export_refl_image.setToolTip("Save the current Scan Charts figure as a PNG or SVG image")
        self.act_export_refl_image.triggered.connect(lambda: self.view_charts.export_image())
        self.act_export_offspec_data = QAction("&Off-Specular Map Data (tab-delimited)…", self)
        self.act_export_offspec_data.setToolTip("The active scan's map in the current axes, spin and normalization")
        self.act_export_offspec_data.triggered.connect(lambda: self._export_offspec(image=False))
        self.act_export_offspec_image = QAction("Off-Specular &Map Image (PNG/SVG)…", self)
        self.act_export_offspec_image.setToolTip("Save the current 2D off-specular map as a PNG or SVG image")
        self.act_export_offspec_image.triggered.connect(lambda: self._export_offspec(image=True))

        self.menu_export.addAction(self.act_batch_export)
        self.menu_export.addSeparator()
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
        has_scans = bool(self.loaded_scans)
        has_curves = self.view_charts.has_export_data()
        scan = self.view_offspec.scan_data
        has_detector = bool(scan is not None and scan.has_detector_2d)
        self.act_batch_export.setEnabled(has_scans)
        for action in (self.act_export_refl_data, self.act_export_pysared_dat, self.act_export_refl_image):
            action.setEnabled(has_curves)
        for action in (self.act_export_offspec_data, self.act_export_offspec_image):
            action.setEnabled(has_detector)

    def open_batch_export_dialog(self):
        """Open the 'Export All' batch export dialog for checked scans."""
        if not self.loaded_scans:
            QMessageBox.information(self, "No Scans Loaded", "Load at least one scan before batch exporting.")
            return None
        dlg = BatchExportDialog(
            self,
            loaded_scans=self.loaded_scans,
            checked_keys=self.session_files_view.get_checked_keys(),
            view_charts=self.view_charts,
            view_offspec=self.view_offspec,
            source_paths=self._loaded_source_paths(),
            is_dark=self.is_dark_mode,
        )
        if dlg.exec() == BatchExportDialog.DialogCode.Accepted:
            res = dlg.last_result
            if res is not None and res.written_files:
                self.status_bar.showMessage(
                    f"Batch exported {len(res.written_files)} file(s) to {res.written_files[0].parent}."
                )
            return res
        return None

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
        self.combo_active_file.setAccessibleName("Active file")
        self.combo_active_file.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_active_file.setMinimumContentsLength(6)
        self.combo_active_file.setMinimumWidth(0)
        self.combo_active_file.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo_active_file.currentIndexChanged.connect(self._on_active_file_combo_changed)
        lbl_active.setBuddy(self.combo_active_file)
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
        self.act_open_session.setIcon(icons.get_icon("folder_open", is_dark=is_d))
        self.act_save_session.setIcon(icons.get_icon("layers", is_dark=is_d))
        self.act_save_session_as.setIcon(icons.get_icon("layers", is_dark=is_d))
        self.menu_recent.setIcon(icons.get_icon("folder", is_dark=is_d))
        self.act_set_import_dir.setIcon(icons.get_icon("folder", is_dark=is_d))
        self.act_refresh_import_dir.setIcon(icons.get_icon("refresh_cw", is_dark=is_d))
        self.act_clear_import_dir.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_open_example.setIcon(icons.get_icon("sparkles", is_dark=is_d))
        self.act_open_example_reduced.setIcon(icons.get_icon("sparkles", is_dark=is_d))
        self.act_unload_file.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_unload_all.setIcon(icons.get_icon("x_circle", is_dark=is_d))
        self.act_reload.setIcon(icons.get_icon("rotate_cw", is_dark=is_d))
        self.act_preferences.setIcon(icons.get_icon("sliders", is_dark=is_d))
        self.act_quick_guide.setIcon(icons.get_icon("info", is_dark=is_d))
        self.act_shortcuts.setIcon(icons.get_icon("sliders", is_dark=is_d))
        self.act_about.setIcon(icons.get_icon("info", is_dark=is_d))
        self.menu_export.setIcon(icons.get_icon("download", is_dark=is_d))
        dark_icon_name = "sun" if is_d else "moon"
        self.act_dark_mode.setIcon(icons.get_icon(dark_icon_name, is_dark=is_d))
        self._rebuild_recent_menu()

        self.session_files_view.set_theme(is_d)
        self.welcome_view.set_theme(is_d)
        self.view_hierarchy.set_theme(is_d)
        self.view_charts.set_theme(is_d)
        self.view_detector.set_theme(is_d)
        self.view_offspec.set_theme(is_d)
        self.view_metadata.set_theme(is_d)
        if self._quick_guide_dialog is not None:
            self._quick_guide_dialog.set_theme(is_d)
        if self._shortcuts_dialog is not None:
            self._shortcuts_dialog.set_theme(is_d)
        refresh_combo_popups(self)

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
        f"pySAview Sessions (*{SESSION_EXTENSION});;"
        "All Files (*.*)"
    )

    _SESSION_FILE_FILTER = (
        f"pySAview Sessions (*{SESSION_EXTENSION});;"
        "HDF5 Session Files (*.h5);;"
        "All Files (*.*)"
    )

    # ------------------------------------------------- Session, Dirty State & Recent Files

    def _connect_session_view_dirty_signals(self) -> None:
        """Connect view display controls so edits to an open .pysaview.h5 session mark dirty."""
        mark_view = lambda *_args: self._mark_session_dirty(analysis_edit=False)

        charts = self.view_charts
        chart_widgets: list[QWidget] = [
            charts.combo_x,
            charts.combo_y,
            charts.combo_norm,
            charts.spin_reference_rate,
            charts.combo_sigma,
            charts.spin_wavelength,
            charts.combo_spin,
            charts.combo_style,
            charts.chk_log_x,
            charts.chk_log_y,
            charts.chk_errors,
            charts.chk_show_legend,
            charts.spin_legend_font_size,
            charts.combo_legend_param,
            charts.chk_show_data_panel,
            charts.spin_axis_font_size,
            charts.chk_waterfall,
            charts.combo_waterfall_mode,
            charts.spin_waterfall_spacing,
            charts.combo_symbol_mode,
        ]
        if hasattr(charts, "spin_style_filter_buttons"):
            chart_widgets.extend(charts.spin_style_filter_buttons.values())
        for controls in charts.spin_style_controls.values():
            chart_widgets.extend([
                controls["colormap"],
                controls["symbol"],
                controls["line_style"],
                controls["line_width"],
                controls["marker_size"],
            ])
            preview = controls.get("preview")
            if preview is not None and hasattr(preview, "rangeChanged"):
                preview.rangeChanged.connect(mark_view)

        det = self.view_detector
        det_widgets: list[QWidget] = [
            det.combo_cmap,
            det.chk_log_img,
            det.chk_show_roi,
            det.combo_spin_filter,
            det.chk_lock_levels,
            det.chk_x_cut_log,
            det.chk_y_cut_log,
        ]

        off = self.view_offspec
        off_widgets: list[QWidget] = [
            off.combo_spin,
            off.spin_min_counts,
            off.combo_y_source,
            off.spin_y0,
            off.spin_y1,
            off.combo_norm,
            off.combo_axes,
            off.chk_log,
            off.chk_show_roi,
            off.chk_show_ref_lines,
            off.combo_cmap,
            off.chk_smooth_map,
            off.spin_smooth_sigma,
            off.spin_wavelength,
            off.btn_cut_h,
            off.btn_cut_v,
            off.chk_roi_sum_cut,
        ]

        for widget in (*chart_widgets, *det_widgets, *off_widgets):
            if isinstance(widget, QAbstractButton):
                widget.toggled.connect(mark_view)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(mark_view)
            elif isinstance(widget, (QDoubleSpinBox, QSpinBox)):
                widget.valueChanged.connect(mark_view)

    def _sync_workspace_visibility(self) -> None:
        """Show the WelcomeView when no scans are loaded, otherwise show the tabbed workspace."""
        if hasattr(self, "workspace_stack"):
            target = self.tabs if self.loaded_scans else self.welcome_view
            if self.workspace_stack.currentWidget() is not target:
                self.workspace_stack.setCurrentWidget(target)
        if hasattr(self, "view_metadata"):
            checked = (
                self.session_files_view.get_checked_keys()
                if hasattr(self, "session_files_view")
                else list(self.loaded_scans.keys())
            )
            self.view_metadata.set_loaded_scans(self.loaded_scans, checked_keys=checked)

    def _update_window_title(self) -> None:
        self._sync_workspace_visibility()
        dirty_prefix = "*" if self._session_dirty else ""
        session_part = f" [{self.current_session_path.name}]" if self.current_session_path is not None else ""
        if not self.loaded_scans:
            if self.current_session_path is not None:
                self.setWindowTitle(f"{dirty_prefix}pySAview — {self.current_session_path.name}")
            else:
                self.setWindowTitle("pySAview")
            return

        key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        scan_data = self.loaded_scans.get(key) if key else None
        if scan_data is None and self.loaded_scans:
            key, scan_data = next(iter(self.loaded_scans.items()))
        display = (scan_data.display_name or Path(str(key)).name) if scan_data is not None else ""
        run_str = f"#{scan_data.metadata.run_number}" if (scan_data and scan_data.metadata.run_number) else ""
        n_total = len(self.loaded_scans)
        file_word = "file" if n_total == 1 else "files"
        self.setWindowTitle(
            f"{dirty_prefix}pySAview — {display} ({run_str}) [{n_total} {file_word} loaded]{session_part}"
        )

    def _set_session_dirty(self, dirty: bool) -> None:
        dirty = bool(dirty)
        if self._session_dirty != dirty:
            self._session_dirty = dirty
            self._update_window_title()

    def _mark_session_dirty(self, *, analysis_edit: bool = False) -> None:
        """Mark the session dirty for analysis edits (always) or workspace/view edits (saved session only)."""
        if self._suppress_dirty_tracking or self._closing or not self.loaded_scans:
            return
        if analysis_edit or self.current_session_path is not None:
            self._set_session_dirty(True)

    def _on_overlay_selection_changed(self, keys: list[str]) -> None:
        self.view_charts.set_overlay_keys(keys)
        self.view_metadata.set_loaded_scans(self.loaded_scans, checked_keys=keys)
        self._mark_session_dirty(analysis_edit=False)

    def _on_sidebar_minimized_changed(self, _minimized: bool) -> None:
        self._mark_session_dirty(analysis_edit=False)

    def _add_recent_path(self, path: Path | str, *, save: bool = True) -> None:
        try:
            resolved = str(Path(path).resolve())
        except OSError:
            resolved = str(path)
        if not resolved:
            return
        updated = _sanitize_recent_paths([resolved, *self.recent_paths])[:MAX_RECENT_PATHS]
        if updated != self.recent_paths:
            self.recent_paths = updated
            self._rebuild_recent_menu()
            if save:
                save_preferences(self)

    def clear_recent_paths(self) -> None:
        """Clear the Recent Files & Sessions list and persist the change."""
        self.recent_paths = []
        self._rebuild_recent_menu()
        save_preferences(self)

    def _rebuild_recent_menu(self) -> None:
        if hasattr(self, "welcome_view"):
            self.welcome_view.set_recent_paths(self.recent_paths)
        if not hasattr(self, "menu_recent"):
            return
        self.menu_recent.clear()
        if not self.recent_paths:
            empty_act = QAction("(No recent files or sessions)", self)
            empty_act.setEnabled(False)
            self.menu_recent.addAction(empty_act)
            return

        name_counts: dict[str, int] = {}
        for p_str in self.recent_paths:
            nm = Path(p_str).name.lower()
            name_counts[nm] = name_counts.get(nm, 0) + 1

        for idx, p_str in enumerate(self.recent_paths[:MAX_RECENT_PATHS]):
            p = Path(p_str)
            is_sess = is_session_extension(p)
            display_name = p.name or p_str
            if name_counts.get(display_name.lower(), 0) > 1 and p.parent.name:
                display_name = f"{display_name} — {p.parent.name}"
            mnemonic = f"&{idx + 1} " if idx < 9 else "1&0 "
            suffix = " [Session]" if is_sess else ""
            act = QAction(f"{mnemonic}{display_name}{suffix}", self)
            act.setData(p_str)
            act.setToolTip(p_str)
            act.setIcon(icons.get_icon("layers" if is_sess else "file_plus", is_dark=self.is_dark_mode))
            act.triggered.connect(lambda _checked=False, target=p_str: self._open_recent_path(target))
            self.menu_recent.addAction(act)

        self.menu_recent.addSeparator()
        act_clear = QAction("Clear Recent", self)
        act_clear.setToolTip("Clear all entries from Recent Files & Sessions")
        act_clear.triggered.connect(lambda _checked=False: self.clear_recent_paths())
        self.menu_recent.addAction(act_clear)

    def _open_recent_path(self, path_str: str) -> None:
        target = Path(path_str)
        if not target.exists():
            norm_target = normalize_path_key(path_str)
            self.recent_paths = [p for p in self.recent_paths if normalize_path_key(p) != norm_target]
            self._rebuild_recent_menu()
            save_preferences(self)
            QMessageBox.warning(
                self,
                "Recent File Not Found",
                f"This file no longer exists and has been removed from Recent Files:\n{target}",
            )
            self.status_bar.showMessage(f"Removed missing recent entry: {target.name}")
            return
        if is_session_path(target):
            self.open_session(target)
        else:
            self.start_load_files([target], clear_existing=False)

    def _confirm_discard_or_save(self, *, action_label: str = "closing") -> bool:
        """If unsaved session edits exist, prompt Save / Discard / Cancel."""
        if not self._session_dirty:
            return True
        if self.current_session_path is not None:
            detail = f"Session '{self.current_session_path.name}' has unsaved changes."
        else:
            detail = "You have unsaved ROI, reduction, or angle-calibration changes in memory."
        reply = QMessageBox.question(
            self,
            "Unsaved Session Changes",
            f"{detail}\n\nSave to a self-contained .pysaview.h5 session before {action_label}?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            return self.save_session()
        if reply == QMessageBox.StandardButton.Discard:
            return True
        return False

    def _collect_session_view_state(self) -> dict[str, Any]:
        return {
            "active_tab": int(self.tabs.currentIndex()),
            "sidebar_minimized": bool(self.session_files_view.is_minimized),
            "charts": self.view_charts.get_session_state(),
            "detector": self.view_detector.get_session_state(),
            "offspec": self.view_offspec.get_session_state(),
        }

    def save_session(self) -> bool:
        """Save the current workspace to ``current_session_path`` or prompt via Save Session As."""
        if not self.loaded_scans:
            QMessageBox.information(
                self,
                "Nothing to Save",
                "Load at least one scan before saving a session.",
            )
            return False
        if self.current_session_path is not None:
            return self._save_session_to_path(self.current_session_path)
        return self.save_session_as()

    def _pick_existing_dir(self, *candidates: Path | str | None) -> Path:
        """Return the first existing directory (or nearest existing ancestor), falling back to home."""
        for raw in candidates:
            found = _existing_directory(raw)
            if found is not None:
                return found
        return Path.home()

    def save_session_as(self) -> bool:
        """Prompt for a ``.pysaview.h5`` destination and save the current workspace."""
        if not self.loaded_scans:
            QMessageBox.information(
                self,
                "Nothing to Save",
                "Load at least one scan before saving a session.",
            )
            return False
        if self.current_session_path is not None:
            suggested = str(self.current_session_path)
        else:
            base_dir = self._pick_existing_dir(
                self.last_session_directory,
                self.last_export_directory,
                self.last_load_directory,
            )
            stem = "session"
            if self.active_file_path is not None and self.active_file_path.stem:
                stem = self.active_file_path.stem
            suggested = str(base_dir / f"{stem}{SESSION_EXTENSION}")

        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save pySAview Session",
            suggested,
            self._SESSION_FILE_FILTER,
        )
        if not chosen:
            return False

        target = Path(chosen)
        lower_name = target.name.lower()
        if not target.suffix:
            target = Path(f"{chosen}{SESSION_EXTENSION}")
        elif lower_name.endswith(".pysaview"):
            target = Path(f"{chosen}.h5")
        return self._save_session_to_path(target)

    def _save_session_to_path(self, target_path: Path | str) -> bool:
        """Validate destination and write a self-contained ``.pysaview.h5`` session."""
        if self._load_jobs:
            QMessageBox.information(
                self,
                "Loading in Progress",
                "Please wait for file loading to finish before saving the session.",
            )
            return False

        target = Path(target_path)
        raw_sources = self._raw_measurement_source_paths()
        try:
            validate_output_path(target, source_paths=raw_sources, allow_session=True)
            if not is_session_extension(target):
                raise ValueError(
                    f"Save pySAview sessions to a '{SESSION_EXTENSION}' file (got '{target.name}')."
                )
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Session Output Path", str(exc))
            return False

        # Flush any pending debounced background ROI edit and stop background HDF5 readers.
        if self.view_detector._bkg_emit_timer.isActive():
            self.view_detector._bkg_emit_timer.stop()
            self.view_detector._flush_bkg_roi_changed()
        self.view_detector._play_timer.stop()
        was_offspec_busy = bool(getattr(self.view_offspec, "_jobs", None))
        self.view_offspec.shutdown()

        # Collect scans in exact sidebar order.
        ordered_keys = self.session_files_view.ordered_keys()
        for k in self.loaded_scans:
            if k not in ordered_keys:
                ordered_keys.append(k)
        ordered_scans = [self.loaded_scans[k] for k in ordered_keys if k in self.loaded_scans]
        checked_keys = self.session_files_view.get_checked_keys()
        active_key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        view_state = self._collect_session_view_state()

        try:
            saved_path = write_session_file(
                target,
                ordered_scans,
                checked_keys=checked_keys,
                active_key=active_key,
                view_state=view_state,
                readers=self.loaded_readers,
                source_paths=raw_sources,
                original_import_folder=str(self.import_directory or ""),
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save Session Failed",
                f"Failed to save session:\n{target}\n\n{exc}",
            )
            return False

        self.current_session_path = saved_path
        self.last_session_directory = str(saved_path.parent)
        self._session_dirty = False
        self._update_window_title()
        self._add_recent_path(saved_path)

        if (
            was_offspec_busy
            and self.tabs.currentWidget() is self.view_offspec
            and self.view_offspec._map is None
            and self.view_offspec.scan_data is not None
            and self.view_offspec.scan_data.has_detector_2d
        ):
            self.view_offspec._request_compute()

        size_mb = (saved_path.stat().st_size / (1024 * 1024)) if saved_path.exists() else 0.0
        n_scans = len(ordered_scans)
        self.status_bar.showMessage(
            f"Saved session: {saved_path.name} ({size_mb:.2f} MB, {n_scans} scan{'s' if n_scans != 1 else ''})."
        )
        return True

    def open_session_dialog(self) -> bool:
        """Prompt for a ``.pysaview.h5`` file and load it as the active session."""
        start_dir = str(
            self._pick_existing_dir(
                self.current_session_path.parent if self.current_session_path is not None else None,
                self.last_session_directory,
                self.last_load_directory,
            )
        )

        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open pySAview Session",
            start_dir,
            self._SESSION_FILE_FILTER,
        )
        if not chosen:
            return False
        return self.open_session(Path(chosen))

    def open_session(self, path: Path | str) -> bool:
        """Open a self-contained ``.pysaview.h5`` session strictly read-only, replacing the workspace."""
        target = Path(path).resolve()
        if not target.is_file():
            QMessageBox.critical(self, "Session Error", f"Session file does not exist:\n{target}")
            return False

        if not self._confirm_discard_or_save(action_label="opening another session"):
            return False

        try:
            payload = load_session(target)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Open Session Failed",
                f"Failed to open session:\n{target.name}\n\n{exc}",
            )
            return False

        self.cancel_loading()
        prev_defer = getattr(self.view_charts, "_defer_plot", False)
        self._suppress_dirty_tracking = True
        self.view_charts._defer_plot = True
        try:
            self._clear_workspace()
            # Never auto-link or overwrite from an old Import Folder stored as metadata.
            if self.import_directory is not None:
                self.import_directory = None
                self._update_import_folder_ui()

            # Temporarily move off 2D Map so set_active_file doesn't compute with stale settings
            # before OffSpecularView.apply_session_state restores y_source/rows/axes.
            if self.tabs.currentWidget() is self.view_offspec:
                self.tabs.setCurrentIndex(1)

            checked_set = set(payload.checked_keys)
            for scan in payload.scans:
                key = scan.file_path
                reader = payload.readers.pop(key, None)
                self.loaded_scans[key] = scan
                if reader is not None:
                    self.loaded_readers[key] = reader
                is_checked = key in checked_set
                self.view_charts.add_scan(scan, make_checked=is_checked, make_active=False)
                self.session_files_view.blockSignals(True)
                try:
                    self.session_files_view.add_file(scan, is_checked=is_checked, make_active=False)
                finally:
                    self.session_files_view.blockSignals(False)
            payload.close_readers()

            self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())
            self._update_file_combo()

            act_key = (
                payload.active_key
                if (payload.active_key and payload.active_key in self.loaded_scans)
                else (payload.scans[0].file_path if payload.scans else None)
            )
            if act_key is not None:
                self.set_active_file(act_key)

            self.view_charts._defer_plot = prev_defer
            self.view_charts._refresh_axis_combos()

            view_state = payload.view_state if isinstance(payload.view_state, Mapping) else {}
            charts_state = view_state.get("charts")
            if isinstance(charts_state, dict) and charts_state:
                self.view_charts.apply_session_state(charts_state)
                self.plot_font_size = int(round(self.view_charts.spin_axis_font_size.value()))
                self._apply_plot_font_size(update_chart_spin=False)
            elif not prev_defer:
                self.view_charts._update_plot()

            det_state = view_state.get("detector")
            if isinstance(det_state, Mapping):
                self.view_detector.apply_session_state(det_state)

            off_state = view_state.get("offspec")
            if isinstance(off_state, Mapping):
                self.view_offspec.apply_session_state(off_state)

            if "sidebar_minimized" in view_state:
                self.session_files_view.set_minimized(bool(view_state["sidebar_minimized"]))

            tab_idx = view_state.get("active_tab")
            if isinstance(tab_idx, int) and 0 <= tab_idx < self.tabs.count():
                self.tabs.setCurrentIndex(tab_idx)
            elif payload.scans:
                self.tabs.setCurrentIndex(1)

            self.current_session_path = target
            self.last_session_directory = str(target.parent)
            self._session_dirty = False
            self._update_window_title()
        finally:
            self.view_charts._defer_plot = prev_defer
            self._suppress_dirty_tracking = False

        self._add_recent_path(target)
        n_scans = len(payload.scans)
        self.status_bar.showMessage(
            f"Opened session: {target.name} ({n_scans} scan{'s' if n_scans != 1 else ''})."
        )
        return True

    def _on_action_open(self) -> None:
        warm_scipy_special_async()
        start_dir = str(self._pick_existing_dir(self.last_load_directory))
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open / Add Scan or Reduced Reflectivity File(s)",
            start_dir,
            self._OPEN_FILE_FILTER,
        )
        if file_paths:
            paths = [Path(p) for p in file_paths]
            self.last_load_directory = str(paths[0].resolve().parent)
            session_paths = [p for p in paths if is_session_path(p)]
            other_paths = [p for p in paths if not is_session_path(p)]
            if session_paths:
                if self.open_session(session_paths[0]) and other_paths:
                    self.start_load_files(other_paths, clear_existing=False)
                return
            # Opening individual or multi-selected files appends by default without unloading existing scans.
            self.start_load_files(other_paths, clear_existing=False)

    def _on_action_add(self) -> None:
        """Backward-compatible alias: Open now appends selected files by default."""
        self._on_action_open()

    def unload_all_files(self) -> None:
        """Unload every scan from the current session."""
        self.cancel_loading()
        self._clear_workspace()
        self._update_file_combo()
        self._update_window_title()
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
        start_dir = str(self._pick_existing_dir(self.import_directory, self.last_load_directory))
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
        key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        if not key:
            return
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
            if self.current_session_path is not None:
                self.status_bar.showMessage(
                    "Active scan is embedded in a session file; original source files are not on disk."
                )
            return
        if self.active_file_path and self.active_file_path.exists():
            self._release_reader_for_reload(key)
            self.start_load_files(
                [self.active_file_path],
                replace_reduced=True,
                reloaded_keys=[key],
            )
        elif scan is not None and scan.nexus_source_path:
            self.status_bar.showMessage(
                "Active scan is embedded in a session file; original source file is not on disk."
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
        raw = str(path)
        if raw in self.loaded_scans:
            return raw
        raw_norm = normalize_path_key(raw)
        for key in self.loaded_scans:
            if key and normalize_path_key(key) == raw_norm:
                return key
        try:
            target = str(Path(path).resolve())
        except OSError:
            target = raw
        if target in self.loaded_scans:
            return target
        target_norm = normalize_path_key(target)
        for key, scan in self.loaded_scans.items():
            if key and normalize_path_key(key) == target_norm:
                return key
            if any(normalize_path_key(p) in (raw_norm, target_norm) for p in scan.all_source_paths()):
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
                    reader = NexusReader(key)
                    self.loaded_readers[key] = reader
                    active_key = self._active_scan_key or (
                        str(self.active_file_path) if self.active_file_path else None
                    )
                    if active_key and normalize_path_key(active_key) == normalize_path_key(key):
                        if self.view_hierarchy.reader is None:
                            self.view_hierarchy.set_reader(reader, owned=False)
                        if self.view_detector.reader is None:
                            self.view_detector.set_data(reader, scan)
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
            self._active_scan_key = key

        if not was_existing:
            self._mark_session_dirty(analysis_edit=False)

        return key, was_existing, was_active

    def _remove_loaded_keys(self, keys: list[str]) -> bool:
        """Remove one or more loaded scans cleanly; returns True if the active scan was removed."""
        if not keys:
            return False
        active_removed = False
        active_key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        active_norm = normalize_path_key(active_key) if active_key else None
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
        if not self.loaded_scans:
            self.active_file_path = None
            self._active_scan_key = None
            self.current_session_path = None
            self._session_dirty = False
            self.view_hierarchy.clear_view()
            self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
            self.view_detector._current_frame_data = None
            self.view_detector.img_item.clear()
            self.view_offspec.set_data(None)
            self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))
            self.view_charts.set_active_scan(None)
            self._update_window_title()
        elif active_removed:
            next_key = next(iter(self.loaded_scans.keys()))
            self.set_active_file(next_key)
            self._mark_session_dirty(analysis_edit=False)
        else:
            self._mark_session_dirty(analysis_edit=False)
            self._update_window_title()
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
        self._update_window_title()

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
        self._active_scan_key = None
        self.current_session_path = None
        self._session_dirty = False
        self.session_files_view.clear_all()
        self.view_charts.clear_scans()
        self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
        self.view_detector._current_frame_data = None
        self.view_detector.img_item.clear()
        self.view_offspec.set_data(None)
        self.view_hierarchy.clear_view()
        self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))
        self._update_file_combo()
        self._update_window_title()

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
            if job.token == self._load_token and self._load_dialog is not None:
                self._load_dialog.close()
                self._load_dialog.deleteLater()
                self._load_dialog = None
            if not self._load_jobs:
                self.view_charts._defer_plot = False
            self._recover_unreloaded_readers(getattr(job, "reloaded_keys", []), job.accepted)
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
            self._update_window_title()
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
                if job.accepted and refresh_ctx is None:
                    for p in job.accepted:
                        scan = self.loaded_scans.get(str(p))
                        recent_target: Path | str = p
                        if scan is not None and scan.is_reduced and scan.reduced_info is not None:
                            if scan.reduced_info.summary_path:
                                recent_target = scan.reduced_info.summary_path
                            elif scan.source_files:
                                recent_target = scan.source_files[0]
                        self._add_recent_path(recent_target, save=False)
                    save_preferences(self)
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
            self._update_window_title()
        finally:
            self.view_charts._defer_plot = prev_defer

        if not prev_defer:
            self.view_charts._refresh_axis_combos()
            self.view_charts._update_plot()

        self.last_load_directory = str(target.parent)
        return target

    def load_file(self, path: Path | str, make_active: bool = True) -> bool:
        """Load and parse a single NeXus, pySAred reduced, or ``.pysaview.h5`` session file."""
        target = Path(path).resolve()
        if not target.exists():
            QMessageBox.critical(self, "File Error", f"File does not exist:\n{target}")
            return False

        if is_session_path(target):
            return self.open_session(target)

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
            self._add_recent_path(target, save=False)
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
                        self._add_recent_path(
                            payload.summary_path or (payload.dat_paths[0] if payload.dat_paths else loaded_path),
                            save=False,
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

        prev_key = self._active_scan_key
        target = Path(key)
        scan_data = self.loaded_scans[key]
        reader = self.loaded_readers.get(key)
        if not scan_data.is_reduced and reader is None:
            return

        self._active_scan_key = key
        self.active_file_path = target

        # Update views without triggering spurious dirty signals while switching active scan
        prev_suppress = self._suppress_dirty_tracking
        self._suppress_dirty_tracking = True
        try:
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
        finally:
            self._suppress_dirty_tracking = prev_suppress

        # Update window title and status bar
        display = scan_data.display_name or target.name
        n_steps = len(next(iter(scan_data.variables.values())).data) if scan_data.variables else 0
        run_str = f"#{scan_data.metadata.run_number}" if scan_data.metadata.run_number else ""
        n_total = len(self.loaded_scans)
        self._update_window_title()
        if scan_data.is_reduced and scan_data.reduced_info is not None:
            n_ch = len(scan_data.reduced_info.channels)
            self.status_bar.showMessage(
                f"Active: {display} (pySAred {scan_data.reduced_info.mode})  |  Run: {run_str}  |  "
                f"Points: {n_steps} ({n_ch} ch)  |  Total Loaded: {n_total}"
            )
        else:
            if target.exists():
                size_tag = f"({target.stat().st_size / (1024 * 1024):.2f} MB)"
            elif scan_data.nexus_source_path:
                size_tag = "(session)"
            else:
                size_tag = "(0.00 MB)"
            self.status_bar.showMessage(
                f"Active: {display} {size_tag}  |  Run: {run_str}  |  Steps: {n_steps}  |  Total Loaded: {n_total}"
            )

    def unload_active_file(self) -> None:
        """Unload the currently active file from the current pySAview session."""
        key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        if key is None:
            return

        self.cancel_loading()
        self._release_reader_for_reload(key)

        closed_scan = self.loaded_scans.pop(key, None)
        if closed_scan is not None:
            for p in closed_scan.all_source_paths():
                self._file_snapshots.pop(normalize_path_key(p), None)

        self.view_charts.remove_scan(key)
        self.session_files_view.blockSignals(True)
        try:
            self.session_files_view.remove_file(key)
        finally:
            self.session_files_view.blockSignals(False)
        self.view_charts.set_overlay_keys(self.session_files_view.get_checked_keys())
        self._update_file_combo()

        if self.loaded_scans:
            next_key = next(iter(self.loaded_scans.keys()))
            self._mark_session_dirty(analysis_edit=False)
            self.set_active_file(next_key)
        else:
            self.active_file_path = None
            self._active_scan_key = None
            self.current_session_path = None
            self._session_dirty = False
            self.view_hierarchy.clear_view()
            self.view_detector.set_data(None, ScanData("", ScanMetadata(), {}))
            self.view_detector._current_frame_data = None
            self.view_detector.img_item.clear()
            self.view_offspec.set_data(None)
            self.view_metadata.set_data(ScanData("", ScanMetadata(), {}))
            self.view_charts.set_active_scan(None)
            self._update_window_title()
            self.status_bar.showMessage("Ready. Open NeXus (.nxs) or pySAred reduced (.dat / summary .txt) files to begin.")

    # Backward-compatible alias for older callers/tests referencing the former "close" name.
    close_active_file = unload_active_file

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

        cur_key = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        if cur_key:
            idx = self.combo_active_file.findData(cur_key)
            if idx >= 0:
                self.combo_active_file.setCurrentIndex(idx)
        self.combo_active_file.blockSignals(False)

    def _on_active_file_combo_changed(self, index: int) -> None:
        key = self.combo_active_file.itemData(index)
        if key:
            self.set_active_file(str(key))

    def _on_detector_roi_applied(self, roi_counts: Any, roi_bounds: tuple[float, float, float, float]) -> None:
        """Update scan plot view when a new ROI is applied from detector view."""
        cur_path = self._active_scan_key or (str(self.active_file_path) if self.active_file_path else None)
        self.view_charts.update_roi_counts(roi_counts, roi_bounds, file_path=cur_path)
        self.view_offspec.refresh_roi()
        self._sync_workspace_visibility()
        self._mark_session_dirty(analysis_edit=True)
        x0, x1, y0, y1 = roi_bounds
        self.status_bar.showMessage(
            f"User ROI Applied to Scan Charts: X [{x0:.0f}..{x1:.0f}], Y [{y0:.0f}..{y1:.0f}]  |  Total ROI Counts: {np.sum(roi_counts):,.0f}"
        )

    def _should_defer_charts(self) -> bool:
        """True when the window is live on-screen and the user is viewing a tab other than Scan Charts."""
        return self.isVisible() and self.tabs.currentWidget() is not self.view_charts

    def _on_detector_bkg_roi_changed(self, _file_path: str) -> None:
        """Sync background ROI edits from Detector Image into Scan Charts and 2D Map."""
        self.view_charts.refresh_reduction(defer_if_hidden=self._should_defer_charts())
        self.view_offspec.refresh_reduction()
        self._mark_session_dirty(analysis_edit=True)

    def _on_offspec_curvature_changed(self, _file_path: str) -> None:
        """Sync curvature changes from 2D Map into Scan Charts."""
        self.view_charts.refresh_reduction(defer_if_hidden=self._should_defer_charts())
        self._mark_session_dirty(analysis_edit=True)

    def _on_offspec_calibration_changed(self, _file_path: str) -> None:
        """Track explicit per-scan angle calibration edits as unsaved session changes."""
        self._mark_session_dirty(analysis_edit=True)

    def _on_charts_curvature_changed(self, _file_path: str) -> None:
        """Sync curvature changes from Scan Charts into 2D Map."""
        self.view_offspec.refresh_reduction()
        self._mark_session_dirty(analysis_edit=True)

    def _on_charts_background_toggled(self, _file_path: str) -> None:
        """Sync background subtraction toggle from Scan Charts into Detector Image and 2D Map."""
        self.view_detector.sync_from_scan()
        self.view_offspec.refresh_reduction()
        self._mark_session_dirty(analysis_edit=True)

    def _on_charts_reduction_changed(self, _file_path: str) -> None:
        """Track per-scan ReductionParams edits as unsaved session changes."""
        self._mark_session_dirty(analysis_edit=True)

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
        session_paths = [p for p in local_paths if p.is_file() and is_session_path(p)]
        if session_paths:
            other_valid = [
                p for p in local_paths
                if p.is_file() and not is_session_path(p) and is_supported_scan_path(p)
            ]
            if self.open_session(session_paths[0]) and other_valid:
                self.start_load_files(other_valid, clear_existing=False)
            return
        valid_paths = [p for p in local_paths if p.is_file() and is_supported_scan_path(p)]
        if valid_paths:
            self.last_load_directory = str(valid_paths[0].resolve().parent)
            self.start_load_files(valid_paths, clear_existing=False)
        elif local_paths:
            self.status_bar.showMessage(
                "Unsupported drop target. Drop .nxs/.h5 scans, pySAred .dat/summary .txt files, "
                ".pysaview.h5 sessions, or a single folder."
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
        if self._session_dirty and not self._confirm_discard_or_save(action_label="closing"):
            self._closing = False
            self._update_auto_refresh_timer()
            event.ignore()
            return
        if self._quick_guide_dialog is not None:
            self._quick_guide_dialog.close()
        if self._shortcuts_dialog is not None:
            self._shortcuts_dialog.close()
        save_preferences(self)
        self.view_detector.shutdown()
        self.view_offspec.shutdown()
        for reader in self.loaded_readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self.loaded_readers.clear()
        self.view_hierarchy.close()
        super().closeEvent(event)

    def show_quick_guide(self) -> QuickGuideDialog:
        """Show the concise 1-page Quick Guide dialog (Help ▸ Quick Guide…, F1)."""
        if self._quick_guide_dialog is not None:
            self._quick_guide_dialog.close()
            self._quick_guide_dialog.deleteLater()
        dlg = QuickGuideDialog(self, is_dark=self.is_dark_mode)
        self._quick_guide_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def show_shortcuts_dialog(self) -> ShortcutsDialog:
        """Show the keyboard shortcuts reference dialog (Help ▸ Keyboard Shortcuts…)."""
        if self._shortcuts_dialog is not None:
            self._shortcuts_dialog.close()
            self._shortcuts_dialog.deleteLater()
        dlg = ShortcutsDialog(self, is_dark=self.is_dark_mode)
        self._shortcuts_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _show_about(self) -> None:
        show_about_dialog(self)
