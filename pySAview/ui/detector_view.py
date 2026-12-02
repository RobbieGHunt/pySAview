"""2D Detector Frame Viewer with horizontal mirroring, interactive user ROI, and scan chart integration."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor, QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.export_tables import _field, _header_line, write_table
from pySAview.core.models import ScanData
from pySAview.core.off_specular import _written_frames
from pySAview.core.reduction.background import (
    default_bkg_x_bounds,
    resolve_bkg_roi,
    roi_area_ratio,
    rois_overlap_2d,
)
from pySAview.core.reduction.polarization import (
    detect_scan_polarization_mode,
    has_four_channel_flippers,
    pair_spin_frames,
    select_frames,
)
from pySAview.core.roi_record import ROIRecord, save_roi, load_roi
from pySAview.core.nexus_reader import NexusReader
from pySAview.core.scan_calculations import integrate_roi_2d
from pySAview.core.roi import pixel_bounds
from pySAview.ui import icons
from pySAview.ui.flow_layout import (
    FlowContainer,
    FlowLayout,
    configure_compact_combo,
    fit_combo_popup,
    make_flow_group,
)
from pySAview.ui.plot_tools import (
    ScientificAxisItem,
    TABLE_FILTERS,
    ask_output_path,
    export_plot_image,
    install_context_export,
    record_export_directory,
    resolve_dialog_directory,
    tool_button,
)
from pySAview.ui.theme import apply_plot_font_size, apply_plot_theme, get_safe_colormap
from pySAview.ui.wheel_guard import install_wheel_focus_guard


def _detector_tone_color(tone: str, is_dark: bool) -> str:
    """Return WCAG 2.2 AA (>= 4.5:1) semantic text colors for Light and Dark themes."""
    palette = {
        "muted": ("#475569", "#94a3b8"),
        "info": ("#0369a1", "#38bdf8"),
        "accent": ("#0369a1", "#38bdf8"),
        "cyan": ("#0e7490", "#22d3ee"),
        "success": ("#166534", "#4ade80"),
        "warning": ("#92400e", "#fbbf24"),
        "error": ("#b91c1c", "#f87171"),
    }
    light, dark = palette.get(tone, palette["muted"])
    return dark if is_dark else light


class _CompactPlotWidget(pg.PlotWidget):
    """PlotWidget with a compact preferred sizeHint so side-panel scroll areas do not inflate."""

    def sizeHint(self) -> QSize:
        return QSize(180, 120)


class DetectorView(QWidget):
    """Visualizes 2D detector frames oriented and mirrored with interactive user-defined ROI."""

    # Signal emitted when user applies a new ROI: passes (roi_counts_array, (x0, x1, y0, y1))
    roi_applied = pyqtSignal(object, tuple)
    # Signal emitted when background ROI state or X bounds change for the active scan
    bkg_roi_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.reader: NexusReader | None = None
        self.scan_data: ScanData | None = None
        self.session_source_paths = lambda: []  # every loaded file; set by the main window
        self.is_dark_mode: bool = False
        self._current_frame_idx: int = 0
        self._total_frames: int = 0
        self._frame_data: np.ndarray | None = None
        self._frame_dirty: bool = False
        self._frame_total_counts: float | None = None
        self._loaded_cmap_name: str = "viridis"
        self._filtered_indices: list[int] = []
        self._paired_frames: dict[int, int] = {}
        self._current_filtered_pos: int = 0
        self._spin_filter_4ch: bool | None = None
        self._levels_log_mode: bool = True
        self._has_valid_levels: bool = False
        self._roi_status_tone: str = "muted"
        self._roi_status_bold: bool = False
        self._bkg_metrics_tone: str = "muted"
        self._bkg_metrics_bold: bool = False
        self._frame_info_tone: str = "muted"
        self._last_x_cut: dict[str, Any] | None = None
        self._last_y_cut: dict[str, Any] | None = None
        self._plot_font_size: float | None = None
        self._frame_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self._frame_cache_max: int = 24
        self._x_cut_log_state: bool | None = None
        self._y_cut_log_state: bool | None = None
        self._colorbar_log_state: bool | None = None
        self._pending_slider_pos: int | None = None

        # Animation timer for scan play
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(120)  # ~8 fps
        self._play_timer.timeout.connect(self._step_forward)

        # Coalesce rapid slider drags so scrubbing through 1000+ frames never queues stale HDF5 reads
        self._slider_coalesce_timer = QTimer(self)
        self._slider_coalesce_timer.setSingleShot(True)
        self._slider_coalesce_timer.setInterval(0)
        self._slider_coalesce_timer.timeout.connect(self._flush_pending_slider_pos)

        # Debounce timer so dragging the cyan BKG ROI does not trigger 60 Hz full-scan HDF5 reads
        self._bkg_emit_timer = QTimer(self)
        self._bkg_emit_timer.setSingleShot(True)
        self._bkg_emit_timer.setInterval(90)
        self._bkg_emit_timer.timeout.connect(self._flush_bkg_roi_changed)

        # Parented one-shot timers so clipboard "Copied!" reset never fires after widget deletion
        self._copy_x_reset_timer = QTimer(self)
        self._copy_x_reset_timer.setSingleShot(True)
        self._copy_x_reset_timer.setInterval(1500)
        self._copy_x_reset_timer.timeout.connect(lambda: self.btn_copy_x_cut.setText("Copy"))

        self._copy_y_reset_timer = QTimer(self)
        self._copy_y_reset_timer.setSingleShot(True)
        self._copy_y_reset_timer.setInterval(1500)
        self._copy_y_reset_timer.timeout.connect(lambda: self.btn_copy_y_cut.setText("Copy"))

        self._roi_rect_item: pg.RectROI | None = None
        self._bkg_roi_rect_item: pg.RectROI | None = None
        self._updating_roi_internally: bool = False
        self._updating_bkg_internally: bool = False

        # Per-frame auto-fit tracking state
        self._per_frame_rois: list[tuple[float, float, float, float]] | None = None
        self._per_frame_counts: np.ndarray | None = None
        self._auto_fit_active: bool = False

        self._init_ui()

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # ---------------- Top Controls / Scrubber Bar ----------------
        ctrl_bar = FlowContainer(margin=0, h_spacing=8, v_spacing=6)

        self.btn_play = tool_button("Play / pause through the frames")
        self.btn_play.setIcon(icons.get_icon("play", is_dark=self.is_dark_mode))
        self.btn_play.clicked.connect(self._toggle_play)

        self.btn_prev = tool_button("Previous frame")
        self.btn_prev.setIcon(icons.get_icon("chevron_left", is_dark=self.is_dark_mode))
        self.btn_prev.clicked.connect(self._step_backward)

        self.btn_next = tool_button("Next frame")
        self.btn_next.setIcon(icons.get_icon("chevron_right", is_dark=self.is_dark_mode))
        self.btn_next.clicked.connect(self._step_forward)
        for btn in (self.btn_play, self.btn_prev, self.btn_next):
            ctrl_bar.addWidget(btn)

        lbl_spin = QLabel("Spin:")
        self.combo_spin_filter = configure_compact_combo(QComboBox(), min_chars=14)
        self.combo_spin_filter.setAccessibleName("Spin channel filter")
        self._populate_spin_filter_items(four_channel=False)
        lbl_spin.setBuddy(self.combo_spin_filter)
        self.combo_spin_filter.currentIndexChanged.connect(self._on_spin_filter_changed)
        ctrl_bar.addWidget(make_flow_group(lbl_spin, self.combo_spin_filter, spacing=6))

        lbl_step = QLabel("Step:")
        self.spin_step = QSpinBox()
        self.spin_step.setAccessibleName("Frame step index")
        self.spin_step.setRange(0, 0)
        self.spin_step.setMinimumWidth(80)
        self.spin_step.valueChanged.connect(self._on_step_spin_changed)
        lbl_step.setBuddy(self.spin_step)

        self.slider_step = QSlider(Qt.Orientation.Horizontal)
        self.slider_step.setAccessibleName("Frame scrubber slider")
        self.slider_step.setRange(0, 0)
        self.slider_step.setMinimumWidth(40)
        self.slider_step.valueChanged.connect(self._on_slider_changed)
        ctrl_bar.addWidget(
            make_flow_group(lbl_step, self.spin_step, self.slider_step, spacing=6, expanding=True)
        )

        self.chk_log_img = QCheckBox("Log Scale")
        self.chk_log_img.setChecked(True)
        self.chk_log_img.toggled.connect(self._refresh_current_frame)
        ctrl_bar.addWidget(self.chk_log_img)

        self.chk_lock_levels = QCheckBox("Lock Levels")
        self.chk_lock_levels.setChecked(False)
        self.chk_lock_levels.setToolTip(
            "Keep the current color-bar intensity range fixed while stepping or playing through frames"
        )
        self.chk_lock_levels.toggled.connect(self._on_lock_levels_toggled)
        self.btn_auto_levels = QPushButton("Auto Levels")
        self.btn_auto_levels.setAccessibleName("Auto-fit color-bar intensity levels")
        self.btn_auto_levels.setToolTip("Reset color-bar intensity levels to fit the current detector frame")
        self.btn_auto_levels.clicked.connect(self._auto_level_image)
        ctrl_bar.addWidget(make_flow_group(self.chk_lock_levels, self.btn_auto_levels, spacing=6))

        self.chk_show_roi = QCheckBox("Show ROI")
        self.chk_show_roi.setChecked(True)
        self.chk_show_roi.toggled.connect(self._toggle_roi_visibility)
        ctrl_bar.addWidget(self.chk_show_roi)

        lbl_cmap = QLabel("Colormap:")
        self.combo_cmap = configure_compact_combo(QComboBox(), min_chars=8)
        self.combo_cmap.setAccessibleName("2D detector colormap")
        self.combo_cmap.addItems(["viridis", "turbo", "inferno", "plasma", "cividis", "gray", "magma"])
        self.combo_cmap.setCurrentText("viridis")
        fit_combo_popup(self.combo_cmap)
        lbl_cmap.setBuddy(self.combo_cmap)
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_changed)
        ctrl_bar.addWidget(make_flow_group(lbl_cmap, self.combo_cmap, spacing=6))

        main_layout.addWidget(ctrl_bar)

        # ---------------- Central Splitter: 2D Image + ROI Controls & 1D Profiles ----------------
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(True)
        splitter.setMinimumSize(0, 0)
        splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        # Left / Center: 2D Detector Image
        img_container = QWidget()
        img_container.setMinimumSize(0, 0)
        img_container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        img_layout = QVBoxLayout(img_container)
        img_layout.setContentsMargins(0, 0, 0, 0)
        img_layout.setSpacing(6)

        # Interactive 2D Image Toolbar
        img_toolbar = FlowContainer(margin=0, h_spacing=6, v_spacing=4)

        # Icon-only tools, matching the Scan Charts and Off-Specular toolbars.
        self.btn_img_pan = tool_button("Pan: drag to move the detector image", checkable=True)
        self.btn_img_pan.setChecked(True)
        self.btn_img_pan.clicked.connect(self._set_img_mouse_mode_pan)
        self.btn_img_box_zoom = tool_button("Box zoom: drag a rectangle to zoom", checkable=True)
        self.btn_img_box_zoom.clicked.connect(self._set_img_mouse_mode_box_zoom)
        self.img_mouse_group = QButtonGroup(self)
        self.img_mouse_group.addButton(self.btn_img_pan)
        self.img_mouse_group.addButton(self.btn_img_box_zoom)
        self.btn_img_zoom_in = tool_button("Zoom in")
        self.btn_img_zoom_in.clicked.connect(self._img_zoom_in)
        self.btn_img_zoom_out = tool_button("Zoom out")
        self.btn_img_zoom_out.clicked.connect(self._img_zoom_out)
        self.btn_img_reset = tool_button("Fit the whole frame")
        self.btn_img_reset.clicked.connect(self._img_reset_view)
        self.btn_img_export = tool_button("Export the frame as a PNG or SVG image")
        self.btn_img_export.clicked.connect(self.export_image)
        for btn in (
            self.btn_img_pan,
            self.btn_img_box_zoom,
            self.btn_img_zoom_in,
            self.btn_img_zoom_out,
            self.btn_img_reset,
            self.btn_img_export,
        ):
            img_toolbar.addWidget(btn)

        self.lbl_img_coords = QLabel("Pixel: (X: ----, Y: ----)  |  Counts: --------")
        self.lbl_img_coords.setMinimumWidth(0)
        self.lbl_img_coords.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.lbl_img_coords.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        img_toolbar.addWidget(self.lbl_img_coords)

        img_layout.addWidget(img_toolbar)

        # Per-frame angles, spin and counts on its own full-width line so nothing clips at larger font sizes.
        self.lbl_frame_info = QLabel("")
        self.lbl_frame_info.setMinimumWidth(0)
        self.lbl_frame_info.setWordWrap(True)
        self.lbl_frame_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        img_layout.addWidget(self.lbl_frame_info)

        self.plot_2d = pg.PlotWidget()
        self.plot_2d.setMinimumSize(0, 0)
        self.plot_2d.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.plot_2d.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.plot_2d.setAspectLocked(True)
        self.plot_2d.showGrid(x=False, y=False)
        self.plot_2d.getViewBox().setMouseMode(pg.ViewBox.PanMode)
        self.plot_2d.getViewBox().setCursor(QCursor(Qt.CursorShape.CrossCursor))
        self.plot_2d.scene().sigMouseMoved.connect(self._on_mouse_moved_2d)
        self.plot_2d.installEventFilter(self)
        self.img_item = pg.ImageItem()
        self.img_item.setColorMap(get_safe_colormap("viridis"))
        self.plot_2d.addItem(self.img_item)
        self.colorbar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=get_safe_colormap("viridis"),
            interactive=True,
            width=14,
        )
        self.colorbar.setImageItem(self.img_item, insert_in=self.plot_2d.getPlotItem())

        apply_plot_theme(self.plot_2d, self.is_dark_mode)
        self._style_colorbar()
        img_layout.addWidget(self.plot_2d, 1)
        splitter.addWidget(img_container)

        # Right: Interactive ROI Definition & 1D Cuts (scrollable when compressed)
        sidebar_container = QWidget()
        sidebar_container.setMinimumSize(0, 0)
        sidebar_layout = QVBoxLayout(sidebar_container)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(10)

        # 1. Interactive ROI Definition Card
        roi_ctrl_group = QGroupBox("Define Region of Interest (ROI)")
        roi_ctrl_group.setMinimumSize(0, 0)
        roi_ctrl_layout = QVBoxLayout(roi_ctrl_group)
        roi_ctrl_layout.setSpacing(8)

        inputs_grid = QHBoxLayout()
        inputs_grid.setSpacing(6)

        # X bounds
        vbox_x = QVBoxLayout()
        lbl_x0 = QLabel("X Min:")
        vbox_x.addWidget(lbl_x0)
        self.spin_x0 = QSpinBox()
        self.spin_x0.setAccessibleName("Signal ROI X Min")
        self.spin_x0.setMinimumWidth(55)
        self.spin_x0.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_x0.setRange(0, 1023)
        self.spin_x0.valueChanged.connect(self._on_spin_roi_changed)
        lbl_x0.setBuddy(self.spin_x0)
        vbox_x.addWidget(self.spin_x0)

        lbl_x1 = QLabel("X Max:")
        vbox_x.addWidget(lbl_x1)
        self.spin_x1 = QSpinBox()
        self.spin_x1.setAccessibleName("Signal ROI X Max")
        self.spin_x1.setMinimumWidth(55)
        self.spin_x1.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_x1.setRange(0, 1024)
        self.spin_x1.valueChanged.connect(self._on_spin_roi_changed)
        lbl_x1.setBuddy(self.spin_x1)
        vbox_x.addWidget(self.spin_x1)
        inputs_grid.addLayout(vbox_x)

        # Y bounds
        vbox_y = QVBoxLayout()
        lbl_y0 = QLabel("Y Min:")
        vbox_y.addWidget(lbl_y0)
        self.spin_y0 = QSpinBox()
        self.spin_y0.setAccessibleName("Signal ROI Y Min")
        self.spin_y0.setMinimumWidth(55)
        self.spin_y0.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_y0.setRange(0, 1023)
        self.spin_y0.valueChanged.connect(self._on_spin_roi_changed)
        lbl_y0.setBuddy(self.spin_y0)
        vbox_y.addWidget(self.spin_y0)

        lbl_y1 = QLabel("Y Max:")
        vbox_y.addWidget(lbl_y1)
        self.spin_y1 = QSpinBox()
        self.spin_y1.setAccessibleName("Signal ROI Y Max")
        self.spin_y1.setMinimumWidth(55)
        self.spin_y1.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_y1.setRange(0, 1024)
        self.spin_y1.valueChanged.connect(self._on_spin_roi_changed)
        lbl_y1.setBuddy(self.spin_y1)
        vbox_y.addWidget(self.spin_y1)
        inputs_grid.addLayout(vbox_y)

        roi_ctrl_layout.addLayout(inputs_grid)

        # Action buttons for ROI
        btns_row = FlowLayout(margin=0, h_spacing=6, v_spacing=6)
        self.btn_apply_roi = QPushButton("Apply ROI to Scan Chart")
        self.btn_apply_roi.setIcon(icons.get_icon("chart", is_dark=self.is_dark_mode))
        self.btn_apply_roi.clicked.connect(self._apply_roi_to_scan_chart)
        btns_row.addWidget(self.btn_apply_roi)

        self.btn_auto_fit = QPushButton("Auto-Fit ROI")
        self.btn_auto_fit.setIcon(icons.get_icon("sparkles", is_dark=self.is_dark_mode))
        self.btn_auto_fit.setStyleSheet("font-weight: 600;")
        self.btn_auto_fit.setToolTip("Automatically adjust ROI to center on reflection peak across frames")
        self.btn_auto_fit.clicked.connect(self._on_auto_fit_clicked)
        btns_row.addWidget(self.btn_auto_fit)

        self.btn_reset_roi = QPushButton("Reset to File ROI")
        self.btn_reset_roi.setIcon(icons.get_icon("refresh_cw", is_dark=self.is_dark_mode))
        self.btn_reset_roi.clicked.connect(self._reset_to_file_roi)
        btns_row.addWidget(self.btn_reset_roi)
        roi_ctrl_layout.addLayout(btns_row)

        sidecar_row = FlowLayout(margin=0, h_spacing=6, v_spacing=6)
        self.btn_save_roi = QPushButton("Save ROI…")
        self.btn_load_roi = QPushButton("Load ROI…")
        self.btn_save_roi.clicked.connect(self._save_roi_definition)
        self.btn_load_roi.clicked.connect(self._load_roi_definition)
        self.btn_load_roi.setToolTip("Explicitly load a fixed ROI into this scan only; review it for drift before applying.")
        sidecar_row.addWidget(self.btn_save_roi)
        sidecar_row.addWidget(self.btn_load_roi)
        roi_ctrl_layout.addLayout(sidecar_row)

        self.lbl_roi_status = QLabel("Drag yellow box on detector to adjust ROI.")
        self.lbl_roi_status.setWordWrap(True)
        self.lbl_roi_status.setMinimumWidth(0)
        self.lbl_roi_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        roi_ctrl_layout.addWidget(self.lbl_roi_status)

        self.lbl_roi_metrics = QLabel("ROI Counts: --")
        self.lbl_roi_metrics.setWordWrap(True)
        self.lbl_roi_metrics.setMinimumWidth(0)
        self.lbl_roi_metrics.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        roi_ctrl_layout.addWidget(self.lbl_roi_metrics)

        sidebar_layout.addWidget(roi_ctrl_group)

        # 1b. Background ROI Card (freely resizable; area-scaled k = A_sig / A_bkg when size differs)
        bkg_ctrl_group = QGroupBox("Background ROI (pySAred 1.5.3)")
        bkg_ctrl_group.setMinimumSize(0, 0)
        bkg_layout = QVBoxLayout(bkg_ctrl_group)
        bkg_layout.setSpacing(6)

        self.chk_enable_bkg = QCheckBox("Enable background ROI subtraction")
        self.chk_enable_bkg.setToolTip(
            "Use a second freely resizable ROI to subtract background counts. "
            "Counts are scaled by exact pixel area ratio k = A_sig / A_bkg (k = 1 matches pySAred 1.5.3 identically)."
        )
        self.chk_enable_bkg.toggled.connect(self._on_bkg_toggled)
        bkg_layout.addWidget(self.chk_enable_bkg)

        bkg_grid = QHBoxLayout()
        bkg_grid.setSpacing(6)

        bkg_vx = QVBoxLayout()
        lbl_bx0 = QLabel("BKG X Min:")
        bkg_vx.addWidget(lbl_bx0)
        self.spin_bkg_x0 = QSpinBox()
        self.spin_bkg_x0.setAccessibleName("Background ROI X Min")
        self.spin_bkg_x0.setKeyboardTracking(False)
        self.spin_bkg_x0.setMinimumWidth(55)
        self.spin_bkg_x0.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_bkg_x0.setRange(0, 1023)
        self.spin_bkg_x0.valueChanged.connect(self._on_bkg_spin_changed)
        lbl_bx0.setBuddy(self.spin_bkg_x0)
        bkg_vx.addWidget(self.spin_bkg_x0)

        lbl_bx1 = QLabel("BKG X Max:")
        bkg_vx.addWidget(lbl_bx1)
        self.spin_bkg_x1 = QSpinBox()
        self.spin_bkg_x1.setAccessibleName("Background ROI X Max")
        self.spin_bkg_x1.setKeyboardTracking(False)
        self.spin_bkg_x1.setMinimumWidth(55)
        self.spin_bkg_x1.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_bkg_x1.setRange(1, 1024)
        self.spin_bkg_x1.valueChanged.connect(self._on_bkg_spin_changed)
        lbl_bx1.setBuddy(self.spin_bkg_x1)
        bkg_vx.addWidget(self.spin_bkg_x1)
        bkg_grid.addLayout(bkg_vx)

        bkg_vy = QVBoxLayout()
        lbl_by0 = QLabel("BKG Y Min:")
        bkg_vy.addWidget(lbl_by0)
        self.spin_bkg_y0 = QSpinBox()
        self.spin_bkg_y0.setAccessibleName("Background ROI Y Min")
        self.spin_bkg_y0.setKeyboardTracking(False)
        self.spin_bkg_y0.setMinimumWidth(55)
        self.spin_bkg_y0.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_bkg_y0.setRange(0, 1023)
        self.spin_bkg_y0.valueChanged.connect(self._on_bkg_spin_changed)
        lbl_by0.setBuddy(self.spin_bkg_y0)
        bkg_vy.addWidget(self.spin_bkg_y0)

        lbl_by1 = QLabel("BKG Y Max:")
        bkg_vy.addWidget(lbl_by1)
        self.spin_bkg_y1 = QSpinBox()
        self.spin_bkg_y1.setAccessibleName("Background ROI Y Max")
        self.spin_bkg_y1.setKeyboardTracking(False)
        self.spin_bkg_y1.setMinimumWidth(55)
        self.spin_bkg_y1.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spin_bkg_y1.setRange(1, 1024)
        self.spin_bkg_y1.valueChanged.connect(self._on_bkg_spin_changed)
        lbl_by1.setBuddy(self.spin_bkg_y1)
        bkg_vy.addWidget(self.spin_bkg_y1)
        bkg_grid.addLayout(bkg_vy)
        bkg_layout.addLayout(bkg_grid)

        self.btn_bkg_auto = QPushButton("Reset BKG to Default (Match Signal Size)")
        self.btn_bkg_auto.setToolTip("Place BKG ROI at pySAred default [x0 - 2w, x0 - w] matching Signal ROI width & Y (k = 1)")
        self.btn_bkg_auto.clicked.connect(self._reset_bkg_to_default)
        bkg_layout.addWidget(self.btn_bkg_auto)

        self.lbl_bkg_metrics = QLabel("BKG ROI inactive (enable to subtract background in Scan Charts).")
        self.lbl_bkg_metrics.setWordWrap(True)
        self.lbl_bkg_metrics.setMinimumWidth(0)
        self.lbl_bkg_metrics.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bkg_layout.addWidget(self.lbl_bkg_metrics)
        sidebar_layout.addWidget(bkg_ctrl_group)

        # 2. 1D Horizontal Cut
        x_cut_hdr = FlowContainer(margin=0, h_spacing=6, v_spacing=4)
        lbl_x_cut = QLabel("Horizontal Profile (X-Cut):")
        lbl_x_cut.setMinimumWidth(0)
        x_cut_hdr.addWidget(lbl_x_cut)
        self.chk_x_cut_log = QCheckBox("Log Y")
        self.chk_x_cut_log.setAccessibleName("Horizontal profile log Y scale")
        self.chk_x_cut_log.setToolTip("Toggle logarithmic Y axis on the horizontal ROI profile (display only)")
        self.chk_x_cut_log.toggled.connect(self._on_profile_log_toggled)
        x_cut_hdr.addWidget(self.chk_x_cut_log)
        self.btn_export_x_cut = QPushButton("Export TSV…")
        self.btn_export_x_cut.setAccessibleName("Export horizontal profile as TSV")
        self.btn_export_x_cut.setToolTip("Save the horizontal (X) ROI profile as tab-delimited text")
        self.btn_export_x_cut.clicked.connect(lambda: self.export_profile("x"))
        self.btn_copy_x_cut = QPushButton("Copy")
        self.btn_copy_x_cut.setAccessibleName("Copy horizontal profile to clipboard")
        self.btn_copy_x_cut.setToolTip("Copy the horizontal (X) ROI profile to the clipboard as tab-delimited text")
        self.btn_copy_x_cut.clicked.connect(lambda: self.copy_profile_to_clipboard("x"))
        x_cut_hdr.addWidget(make_flow_group(self.btn_export_x_cut, self.btn_copy_x_cut, spacing=4))
        sidebar_layout.addWidget(x_cut_hdr)

        self.plot_x_cut = _CompactPlotWidget(
            axisItems={"left": ScientificAxisItem(orientation="left", linear_scientific=False)}
        )
        self.plot_x_cut.showGrid(x=True, y=True, alpha=0.3)
        self.plot_x_cut.setMinimumHeight(100)
        self.plot_x_cut.setMaximumHeight(240)
        apply_plot_theme(self.plot_x_cut, self.is_dark_mode)
        self._x_cut_curve = self.plot_x_cut.plot([], [], connect="finite")
        self._x_cut_bkg_curve = self.plot_x_cut.plot(
            [], [], pen=pg.mkPen("#06b6d4", width=2, style=Qt.PenStyle.DashLine), connect="finite"
        )
        self._x_cut_bkg_curve.setVisible(False)
        self._x_cut_sig_band = pg.LinearRegionItem(
            [0, 1],
            movable=False,
            brush=pg.mkBrush(250, 204, 21, 55),
            pen=pg.mkPen("#facc15", width=1),
        )
        self._x_cut_sig_band.setVisible(False)
        self._x_cut_bkg_band = pg.LinearRegionItem(
            [0, 1],
            movable=False,
            brush=pg.mkBrush(6, 182, 212, 55),
            pen=pg.mkPen("#06b6d4", width=1, style=Qt.PenStyle.DashLine),
        )
        self._x_cut_bkg_band.setVisible(False)
        self.plot_x_cut.addItem(self._x_cut_sig_band)
        self.plot_x_cut.addItem(self._x_cut_bkg_band)
        sidebar_layout.addWidget(self.plot_x_cut)

        # 3. 1D Vertical Cut
        y_cut_hdr = FlowContainer(margin=0, h_spacing=6, v_spacing=4)
        lbl_y_cut = QLabel("Vertical Profile (Y-Cut):")
        lbl_y_cut.setMinimumWidth(0)
        y_cut_hdr.addWidget(lbl_y_cut)
        self.chk_y_cut_log = QCheckBox("Log Y")
        self.chk_y_cut_log.setAccessibleName("Vertical profile log Y scale")
        self.chk_y_cut_log.setToolTip("Toggle logarithmic Y axis on the vertical ROI profile (display only)")
        self.chk_y_cut_log.toggled.connect(self._on_profile_log_toggled)
        y_cut_hdr.addWidget(self.chk_y_cut_log)
        self.btn_export_y_cut = QPushButton("Export TSV…")
        self.btn_export_y_cut.setAccessibleName("Export vertical profile as TSV")
        self.btn_export_y_cut.setToolTip("Save the vertical (Y) ROI profile as tab-delimited text")
        self.btn_export_y_cut.clicked.connect(lambda: self.export_profile("y"))
        self.btn_copy_y_cut = QPushButton("Copy")
        self.btn_copy_y_cut.setAccessibleName("Copy vertical profile to clipboard")
        self.btn_copy_y_cut.setToolTip("Copy the vertical (Y) ROI profile to the clipboard as tab-delimited text")
        self.btn_copy_y_cut.clicked.connect(lambda: self.copy_profile_to_clipboard("y"))
        y_cut_hdr.addWidget(make_flow_group(self.btn_export_y_cut, self.btn_copy_y_cut, spacing=4))
        sidebar_layout.addWidget(y_cut_hdr)

        self.plot_y_cut = _CompactPlotWidget(
            axisItems={"left": ScientificAxisItem(orientation="left", linear_scientific=False)}
        )
        self.plot_y_cut.showGrid(x=True, y=True, alpha=0.3)
        self.plot_y_cut.setMinimumHeight(100)
        self.plot_y_cut.setMaximumHeight(240)
        apply_plot_theme(self.plot_y_cut, self.is_dark_mode)
        self._y_cut_curve = self.plot_y_cut.plot([], [], connect="finite")
        self._apply_profile_labels()
        sidebar_layout.addWidget(self.plot_y_cut)

        for widget, kind in ((self.plot_2d, "frame"), (self.plot_x_cut, "xcut"), (self.plot_y_cut, "ycut")):
            install_context_export(widget, (lambda k=kind: self._default_export_name(k)), self._source_paths)

        sidebar_layout.addStretch()

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setMinimumSize(0, 0)
        sidebar_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        sidebar_scroll.setWidget(sidebar_container)
        splitter.addWidget(sidebar_scroll)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([680, 360])

        main_layout.addWidget(splitter, 1)
        self._apply_semantic_styles()
        install_wheel_focus_guard(self)
        self._install_view_shortcuts()

    def _install_view_shortcuts(self) -> None:
        """Install view-scoped plot shortcuts (L = Log intensity, F = Fit detector view)."""
        for w in self.findChildren(QWidget):
            if isinstance(w, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit)):
                w.installEventFilter(self)
        self._shortcut_log = QShortcut(QKeySequence("L"), self)
        self._shortcut_log.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_log.activated.connect(self._toggle_log_shortcut)

        self._shortcut_fit = QShortcut(QKeySequence("F"), self)
        self._shortcut_fit.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_fit.activated.connect(self._fit_view_shortcut)

    def _toggle_log_shortcut(self) -> None:
        if not self._is_text_or_input_focused() and self.chk_log_img.isEnabled():
            self.chk_log_img.toggle()

    def _fit_view_shortcut(self) -> None:
        if not self._is_text_or_input_focused():
            self.plot_2d.autoRange()

    @property
    def _current_frame_data(self) -> np.ndarray | None:
        if self._frame_dirty:
            self._ensure_frame_loaded()
        return self._frame_data

    @_current_frame_data.setter
    def _current_frame_data(self, value: np.ndarray | None) -> None:
        self._frame_data = value
        self._frame_dirty = False
        self._frame_total_counts = None

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._frame_dirty:
            self._ensure_frame_loaded()

    def hideEvent(self, event) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setIcon(icons.get_icon("play", is_dark=self.is_dark_mode))
        self._slider_coalesce_timer.stop()
        self._pending_slider_pos = None
        if self._bkg_emit_timer.isActive():
            self._flush_bkg_roi_changed()
        super().hideEvent(event)

    def shutdown(self) -> None:
        """Stop all timers and release cached reader reference on window close."""
        self._play_timer.stop()
        self._slider_coalesce_timer.stop()
        self._pending_slider_pos = None
        self._bkg_emit_timer.stop()
        self._copy_x_reset_timer.stop()
        self._copy_y_reset_timer.stop()
        self.reader = None

    def _is_text_or_input_focused(self) -> bool:
        focus = QApplication.focusWidget()
        return isinstance(focus, (QAbstractSpinBox, QLineEdit, QComboBox, QSlider, QTextEdit, QPlainTextEdit))

    def _handle_step_key(self, event) -> bool:
        if self._is_text_or_input_focused() or not self._filtered_indices or not self.btn_next.isEnabled():
            return False
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        if event.key() == Qt.Key.Key_Left:
            self._step_backward()
            return True
        if event.key() == Qt.Key.Key_Right:
            self._step_forward()
            return True
        return False

    def keyPressEvent(self, event) -> None:
        if self._handle_step_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if obj is getattr(self, "plot_2d", None) and event.type() == QEvent.Type.KeyPress:
            if self._handle_step_key(event):
                return True
        if event.type() == QEvent.Type.ShortcutOverride and isinstance(
            obj, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit)
        ):
            if event.key() in (Qt.Key.Key_L, Qt.Key.Key_F) and event.modifiers() == Qt.KeyboardModifier.NoModifier:
                event.accept()
                return True
        return super().eventFilter(obj, event)

    def _set_roi_status(self, text: str, tone: str = "muted", *, bold: bool = False) -> None:
        self._roi_status_tone = tone
        self._roi_status_bold = bold
        self.lbl_roi_status.setText(text)
        self._apply_roi_status_style()

    def _apply_roi_status_style(self) -> None:
        color = _detector_tone_color(self._roi_status_tone, self.is_dark_mode)
        weight = " font-weight: 600;" if self._roi_status_bold else ""
        self.lbl_roi_status.setStyleSheet(f"color: {color};{weight}")

    def _set_bkg_metrics(self, text: str, tone: str = "muted", *, bold: bool = False) -> None:
        self._bkg_metrics_tone = tone
        self._bkg_metrics_bold = bold
        self.lbl_bkg_metrics.setText(text)
        self._apply_bkg_metrics_style()

    def _apply_bkg_metrics_style(self) -> None:
        color = _detector_tone_color(self._bkg_metrics_tone, self.is_dark_mode)
        weight = " font-weight: 600;" if self._bkg_metrics_bold else ""
        self.lbl_bkg_metrics.setStyleSheet(f"color: {color};{weight}")

    def _set_frame_info(self, text: str, tone: str = "muted") -> None:
        self._frame_info_tone = tone
        self.lbl_frame_info.setText(text)
        self._apply_frame_info_style()

    def _apply_frame_info_style(self) -> None:
        color = _detector_tone_color(self._frame_info_tone, self.is_dark_mode)
        weight = " font-weight: 600;" if self._frame_info_tone == "warning" else ""
        self.lbl_frame_info.setStyleSheet(f"color: {color};{weight}")

    def _apply_semantic_styles(self) -> None:
        muted = _detector_tone_color("muted", self.is_dark_mode)
        accent = _detector_tone_color("accent", self.is_dark_mode)
        self.lbl_img_coords.setStyleSheet(f"color: {muted};")
        self.btn_apply_roi.setStyleSheet(f"font-weight: 700; color: {accent};")
        self._apply_frame_info_style()
        self._apply_roi_status_style()
        self._apply_bkg_metrics_style()

    def _set_profile_label(self, plot_widget: pg.PlotWidget, side: str, text: str) -> None:
        text_color = "#f1f5f9" if self.is_dark_mode else "#0f172a"
        style: dict[str, str] = {}
        if self._plot_font_size is not None and np.isfinite(self._plot_font_size) and self._plot_font_size > 0:
            style = {"font-size": f"{self._plot_font_size:g}pt"}
        plot_widget.setLabel(side, text, color=text_color, **style)
        ax = plot_widget.getPlotItem().getAxis(side)
        if ax is not None:
            ax.enableAutoSIPrefix(False)

    def _apply_profile_labels(self) -> None:
        self._set_profile_label(self.plot_x_cut, "bottom", "X Pixel")
        self._set_profile_label(self.plot_x_cut, "left", "Counts")
        self._set_profile_label(self.plot_y_cut, "bottom", "Y Pixel")
        self._set_profile_label(self.plot_y_cut, "left", "Counts")

    def _clear_profile_plots(self) -> None:
        self._x_cut_curve.setData([], [])
        self._x_cut_bkg_curve.setData([], [])
        self._x_cut_bkg_curve.setVisible(False)
        self._x_cut_sig_band.setVisible(False)
        self._x_cut_bkg_band.setVisible(False)
        self._y_cut_curve.setData([], [])

    def _style_colorbar(self) -> None:
        axis = getattr(self.colorbar, "axis", None)
        if axis is None:
            return
        text_color = "#f1f5f9" if self.is_dark_mode else "#0f172a"
        axis_color = "#94a3b8" if self.is_dark_mode else "#475569"
        axis.setPen(pg.mkPen(axis_color, width=1))
        axis.setTextPen(pg.mkPen(axis_color))
        axis.enableAutoSIPrefix(False)
        style: dict[str, str] = {}
        if self._plot_font_size is not None and np.isfinite(self._plot_font_size) and self._plot_font_size > 0:
            size = max(6.0, min(32.0, float(self._plot_font_size)))
            font = QFont()
            font.setPointSizeF(size)
            axis.setTickFont(font)
            style = {"font-size": f"{size:g}pt"}
        is_log = self.chk_log_img.isChecked()
        self._colorbar_log_state = is_log
        label = "log₁₀(counts)" if is_log else "Counts"
        axis.setLabel(label, color=text_color, **style)
        axis.picture = None
        axis.update()

    def _read_cached_frame(self, frame_idx: int) -> np.ndarray | None:
        if self.reader is None or self.scan_data is None:
            return None
        key = (str(self.scan_data.file_path or ""), id(self.reader), int(frame_idx))
        cached = self._frame_cache.get(key)
        if cached is not None:
            self._frame_cache.move_to_end(key)
            return cached
        raw = self.reader.read_detector_frame(frame_idx)
        if raw is None:
            return None
        self._frame_cache[key] = raw
        if len(self._frame_cache) > self._frame_cache_max:
            self._frame_cache.popitem(last=False)
        return raw

    def _ensure_frame_loaded(self) -> None:
        if not self._frame_dirty:
            return
        self._frame_dirty = False
        if 0 <= self._current_filtered_pos < len(self._filtered_indices):
            self._load_frame(self._filtered_indices[self._current_filtered_pos])

    def _is_four_channel(self) -> bool:
        if self.scan_data is None:
            return False
        f1 = self.scan_data.variables.get("Flipper1")
        f2 = self.scan_data.variables.get("Flipper2")
        if f1 is None or f2 is None:
            return False
        return has_four_channel_flippers(
            f1.data,
            f2.data,
            written=getattr(self.scan_data, "written_frames", None),
        )

    def _populate_spin_filter_items(self, *, four_channel: bool) -> None:
        prev = self.combo_spin_filter.currentData() if self.combo_spin_filter.count() > 0 else "all"
        self.combo_spin_filter.blockSignals(True)
        self.combo_spin_filter.clear()
        if four_channel:
            self.combo_spin_filter.addItem("All Frames", "all")
            self.combo_spin_filter.addItem("uu — NSF Up (OFF/OFF)", "uu")
            self.combo_spin_filter.addItem("ud — SF (OFF/ON)", "ud")
            self.combo_spin_filter.addItem("dd — NSF Down (ON/ON)", "dd")
            self.combo_spin_filter.addItem("du — SF (ON/OFF)", "du")
            self.combo_spin_filter.addItem("uu + dd — NSF sum", "sum")
            mapped = {"up": "uu", "down": "dd"}.get(prev, prev)
        else:
            self.combo_spin_filter.addItem("All Frames", "all")
            self.combo_spin_filter.addItem("u — Spin Up (Flipper OFF / 1)", "up")
            self.combo_spin_filter.addItem("d — Spin Down (Flipper ON / 0)", "down")
            self.combo_spin_filter.addItem("u + d — Sum of channels", "sum")
            mapped = {"uu": "up", "dd": "down"}.get(prev, prev)
        idx = self.combo_spin_filter.findData(mapped)
        self.combo_spin_filter.setCurrentIndex(idx if idx >= 0 else 0)
        fit_combo_popup(self.combo_spin_filter)
        self.combo_spin_filter.blockSignals(False)
        self._spin_filter_4ch = bool(four_channel)

    def set_data(self, reader: NexusReader, scan_data: ScanData) -> None:
        """Assign reader and scan data to detector view."""
        if reader is not self.reader:
            self._frame_cache.clear()
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setIcon(icons.get_icon("play", is_dark=self.is_dark_mode))
        self._bkg_emit_timer.stop()
        self._slider_coalesce_timer.stop()
        self._pending_slider_pos = None
        self.reader = reader
        self.scan_data = scan_data
        self._last_x_cut = None
        self._last_y_cut = None

        if not scan_data.has_detector_2d or scan_data.detector_shape is None:
            self._play_timer.stop()
            self._bkg_emit_timer.stop()
            self.btn_play.setIcon(icons.get_icon("play", is_dark=self.is_dark_mode))
            self._frame_data = None
            self._frame_dirty = False
            self._frame_total_counts = None
            self._total_frames = 0
            self._filtered_indices = []
            self._paired_frames = {}
            self.img_item.clear()
            self._clear_profile_plots()
            has_file = bool(scan_data.file_path)
            self._set_frame_info(
                "No 2D detector data (pre-reduced pySAred file)."
                if getattr(scan_data, "is_reduced", False)
                else ("No 2D detector data found in this NeXus file." if has_file else "No scan loaded."),
                tone="muted",
            )
            self.lbl_img_coords.setText("Pixel: (X: ----, Y: ----)  |  Counts: --------")
            self.lbl_roi_metrics.setText("No 2D detector frame loaded." if has_file else "No scan loaded.")
            self._set_roi_status("", tone="muted")
            self._set_bkg_metrics("BKG ROI inactive (enable to subtract background in Scan Charts).", tone="muted")
            for w in (
                self.slider_step, self.spin_step, self.btn_play, self.btn_prev, self.btn_next,
                self.btn_auto_fit, self.btn_apply_roi, self.btn_reset_roi, self.btn_save_roi, self.btn_load_roi,
                self.spin_x0, self.spin_x1, self.spin_y0, self.spin_y1,
                self.combo_spin_filter, self.chk_enable_bkg, self.btn_bkg_auto,
                self.spin_bkg_x0, self.spin_bkg_x1, self.spin_bkg_y0, self.spin_bkg_y1,
                self.chk_log_img, self.chk_lock_levels, self.btn_auto_levels,
                self.chk_show_roi, self.combo_cmap,
                self.chk_x_cut_log, self.btn_export_x_cut, self.btn_copy_x_cut,
                self.chk_y_cut_log, self.btn_export_y_cut, self.btn_copy_y_cut,
                self.btn_img_pan, self.btn_img_box_zoom, self.btn_img_zoom_in,
                self.btn_img_zoom_out, self.btn_img_reset, self.btn_img_export,
            ):
                w.setEnabled(False)
            if self._roi_rect_item is not None:
                self.plot_2d.removeItem(self._roi_rect_item)
                self._roi_rect_item = None
            if self._bkg_roi_rect_item is not None:
                self.plot_2d.removeItem(self._bkg_roi_rect_item)
                self._bkg_roi_rect_item = None
            return

        self._per_frame_rois = None
        self._per_frame_counts = None
        self._auto_fit_active = False
        self._set_roi_status("Drag yellow box on detector to adjust ROI, or click 'Auto-Fit ROI'.", tone="muted")

        record = scan_data.working_roi_record
        if record is not None:
            record.validate_scan(scan_data.detector_shape, scan_data.file_path)
            if record.mode == "tracked":
                self._per_frame_rois = list(record.bounds)
                existing = scan_data.variables.get("ROI_Counts")
                self._per_frame_counts = existing.data.copy() if existing is not None else reader.compute_per_frame_scan_roi(self._per_frame_rois)
                self._auto_fit_active = True
                self._set_roi_status(
                    "Restored this scan's tracked ROI (counting intervals exclude tracking uncertainty).",
                    tone="muted",
                )
            else:
                self._set_roi_status("Restored this scan's fixed ROI.", tone="muted")
        self._total_frames = scan_data.detector_shape[0]
        for w in (
            self.slider_step, self.spin_step, self.btn_play, self.btn_prev, self.btn_next,
            self.btn_auto_fit, self.btn_apply_roi, self.btn_reset_roi, self.btn_save_roi, self.btn_load_roi,
            self.spin_x0, self.spin_x1, self.spin_y0, self.spin_y1,
            self.chk_log_img, self.chk_lock_levels, self.btn_auto_levels,
            self.chk_show_roi, self.combo_cmap,
            self.chk_x_cut_log, self.btn_export_x_cut, self.btn_copy_x_cut,
            self.chk_y_cut_log, self.btn_export_y_cut, self.btn_copy_y_cut,
            self.btn_img_pan, self.btn_img_box_zoom, self.btn_img_zoom_in,
            self.btn_img_zoom_out, self.btn_img_reset, self.btn_img_export,
        ):
            w.setEnabled(True)

        # Setup interactive RectROI with scale and move handles
        if self._roi_rect_item is not None:
            self.plot_2d.removeItem(self._roi_rect_item)
            self._roi_rect_item = None

        initial_roi = (record.bounds[0] if record is not None else None) or scan_data.working_detector_roi or scan_data.detector_roi or (354.0, 382.0, 285.0, 743.0)
        x0, x1, y0, y1 = initial_roi
        pos_x = min(x0, x1)
        pos_y = min(y0, y1)
        size_x = max(1.0, abs(x1 - x0))
        size_y = max(1.0, abs(y1 - y0))

        self._roi_rect_item = pg.RectROI(
            pos=[pos_x, pos_y],
            size=[size_x, size_y],
            pen=pg.mkPen("#facc15", width=2),
            movable=True,
            resizable=True,
        )
        self._roi_rect_item.addScaleHandle([1, 1], [0, 0])
        self._roi_rect_item.addScaleHandle([0, 0], [1, 1])
        self._roi_rect_item.addScaleHandle([1, 0], [0, 1])
        self._roi_rect_item.addScaleHandle([0, 1], [1, 0])
        self._roi_rect_item.sigRegionChanged.connect(self._on_roi_region_changed)

        self.plot_2d.addItem(self._roi_rect_item)
        self._roi_rect_item.setVisible(self.chk_show_roi.isChecked())

        # Setup 2nd Background RectROI (cyan dashed, freely resizable like Signal ROI)
        if self._bkg_roi_rect_item is not None:
            self.plot_2d.removeItem(self._bkg_roi_rect_item)
            self._bkg_roi_rect_item = None

        nx = int(scan_data.detector_shape[1])
        ny = int(scan_data.detector_shape[2])
        params = scan_data.reduction_params
        if params.bkg_roi_bounds is None:
            if params.bkg_x_bounds is None:
                bx0, bx1 = default_bkg_x_bounds(pos_x, pos_x + size_x, nx=nx)
            else:
                bx0, bx1 = params.bkg_x_bounds
            params.bkg_roi_bounds = (float(bx0), float(bx1), float(pos_y), float(pos_y + size_y))
        bx0, bx1, by0, by1 = params.bkg_roi_bounds
        bx_min, bx_max = min(float(bx0), float(bx1)), max(float(bx0), float(bx1))
        by_min, by_max = min(float(by0), float(by1)), max(float(by0), float(by1))
        b_sx = max(1.0, bx_max - bx_min)
        b_sy = max(1.0, by_max - by_min)
        params.bkg_x_bounds = (bx_min, bx_min + b_sx)
        params.bkg_roi_bounds = (bx_min, bx_min + b_sx, by_min, by_min + b_sy)

        self._bkg_roi_rect_item = pg.RectROI(
            pos=[bx_min, by_min],
            size=[b_sx, b_sy],
            pen=pg.mkPen("#06b6d4", width=2, style=Qt.PenStyle.DashLine),
            movable=True,
            resizable=True,
        )
        self._bkg_roi_rect_item.addScaleHandle([1, 1], [0, 0])
        self._bkg_roi_rect_item.addScaleHandle([0, 0], [1, 1])
        self._bkg_roi_rect_item.addScaleHandle([1, 0], [0, 1])
        self._bkg_roi_rect_item.addScaleHandle([0, 1], [1, 0])
        self._bkg_roi_rect_item.sigRegionChanged.connect(self._on_bkg_roi_dragged)
        self._bkg_roi_rect_item.sigRegionChangeFinished.connect(self._flush_bkg_roi_changed)
        self.plot_2d.addItem(self._bkg_roi_rect_item)
        self._bkg_roi_rect_item.setVisible(self.chk_show_roi.isChecked() and params.subtract_background)

        self.chk_enable_bkg.setEnabled(True)
        for sp in (self.spin_bkg_x0, self.spin_bkg_x1, self.spin_bkg_y0, self.spin_bkg_y1):
            sp.setEnabled(True)
        self.btn_bkg_auto.setEnabled(True)
        self._updating_roi_internally = True
        self.spin_x0.setRange(0, max(0, nx - 1))
        self.spin_x1.setRange(1, max(1, nx))
        self.spin_y0.setRange(0, max(0, ny - 1))
        self.spin_y1.setRange(1, max(1, ny))
        self._updating_roi_internally = False
        self._updating_bkg_internally = True
        self.chk_enable_bkg.setChecked(bool(params.subtract_background))
        self.spin_bkg_x0.setRange(0, max(0, nx - 1))
        self.spin_bkg_x1.setRange(1, max(1, nx))
        self.spin_bkg_y0.setRange(0, max(0, ny - 1))
        self.spin_bkg_y1.setRange(1, max(1, ny))
        self.spin_bkg_x0.setValue(max(0, min(nx - 1, int(round(bx_min)))))
        self.spin_bkg_x1.setValue(max(1, min(nx, int(round(bx_min + b_sx)))))
        self.spin_bkg_y0.setValue(max(0, min(ny - 1, int(round(by_min)))))
        self.spin_bkg_y1.setValue(max(1, min(ny, int(round(by_min + b_sy)))))
        self._updating_bkg_internally = False

        self._sync_spinboxes_from_bounds(pos_x, pos_x + size_x, pos_y, pos_y + size_y)

        self._update_spin_filter_options()
        self._update_filtered_indices(reset_pos=True, defer_if_hidden=True)

    def _update_spin_filter_options(self) -> None:
        pol_mode = detect_scan_polarization_mode(self.scan_data)
        is_4ch = pol_mode == "4ch"
        is_polarized = pol_mode in ("2ch", "4ch")
        if self._spin_filter_4ch != is_4ch:
            self._populate_spin_filter_items(four_channel=is_4ch)
        if not is_polarized:
            self.combo_spin_filter.blockSignals(True)
            self.combo_spin_filter.setCurrentIndex(0)
            self.combo_spin_filter.blockSignals(False)
        self.combo_spin_filter.setEnabled(is_polarized)
        self.combo_spin_filter.setToolTip(
            "Filter detector frames by neutron spin state."
            if is_polarized
            else "Unpolarized / NR scan — no active flipper switching detected."
        )

    def _on_spin_filter_changed(self) -> None:
        self._update_filtered_indices(reset_pos=False)

    def _update_filtered_indices(self, reset_pos: bool = False, *, defer_if_hidden: bool = False) -> None:
        self._paired_frames = {}
        if self.scan_data is None or self._total_frames <= 0:
            self._filtered_indices = []
            self.slider_step.setRange(0, 0)
            self.spin_step.setRange(0, 0)
            return

        mode = str(self.combo_spin_filter.currentData() or "all")
        flipper = self.scan_data.variables.get("Flipper1")
        flipper2 = self.scan_data.variables.get("Flipper2")
        f1_data = np.asarray(flipper.data, dtype=float)[:self._total_frames] if flipper is not None else None
        f2_data = np.asarray(flipper2.data, dtype=float)[:self._total_frames] if flipper2 is not None else None
        written = getattr(self.scan_data, "written_frames", None)
        if written is None and self.reader is not None and self.scan_data.detector_path:
            det_root = self.reader.root
            det_rel = self.scan_data.detector_path.lstrip("/")
            if det_rel in det_root:
                written = _written_frames(det_root[det_rel])
        if written is not None and len(written) == self._total_frames and np.any(written):
            written_ok = np.asarray(written, dtype=bool)
        else:
            written_ok = None
        is_4ch = has_four_channel_flippers(f1_data, f2_data, written=written_ok)

        if mode in ("sum", "sum_sf") and f1_data is not None:
            pair_kind = "sf" if mode == "sum_sf" else "nsf"
            th_var = self.scan_data.variables.get("th")
            tth_var = self.scan_data.variables.get("tth")
            if th_var is not None and tth_var is not None:
                ups, downs = pair_spin_frames(
                    th_var.data[:self._total_frames],
                    tth_var.data[:self._total_frames],
                    f1_data,
                    written_ok,
                    flipper2=f2_data if is_4ch else None,
                    pair=pair_kind,
                )
            else:
                mask_w = np.ones(len(f1_data), dtype=bool) if written_ok is None else written_ok[:len(f1_data)]
                if is_4ch and f2_data is not None:
                    if pair_kind == "sf":
                        ups_raw = np.flatnonzero((f1_data == 1) & (f2_data == 0) & mask_w)
                        downs_raw = np.flatnonzero((f1_data == 0) & (f2_data == 1) & mask_w)
                    else:
                        ups_raw = np.flatnonzero((f1_data == 1) & (f2_data == 1) & mask_w)
                        downs_raw = np.flatnonzero((f1_data == 0) & (f2_data == 0) & mask_w)
                else:
                    if pair_kind == "sf":
                        ups_raw = np.zeros(0, dtype=int)
                        downs_raw = np.zeros(0, dtype=int)
                    else:
                        ups_raw = np.flatnonzero((f1_data == 1) & mask_w)
                        downs_raw = np.flatnonzero((f1_data == 0) & mask_w)
                n_p = min(ups_raw.size, downs_raw.size)
                ups, downs = ups_raw[:n_p], downs_raw[:n_p]
            self._paired_frames = {int(u): int(d) for u, d in zip(ups, downs)}
            self._filtered_indices = [int(u) for u in ups]
        elif mode == "all" or f1_data is None:
            self._filtered_indices = [int(i) for i in select_frames(self._total_frames, None, "all", written_ok)]
        else:
            sel = select_frames(
                self._total_frames,
                f1_data,
                mode,
                written_ok,
                flipper2=f2_data if is_4ch else None,
            )
            self._filtered_indices = [int(i) for i in sel]

        if not self._filtered_indices:
            self._current_frame_data = None
            self._last_x_cut = None
            self._last_y_cut = None
            self.img_item.clear()
            self._clear_profile_plots()
            self.slider_step.blockSignals(True)
            self.spin_step.blockSignals(True)
            self.slider_step.setRange(0, 0)
            self.spin_step.setRange(0, 0)
            self.slider_step.setValue(0)
            self.spin_step.setValue(0)
            self.slider_step.blockSignals(False)
            self.spin_step.blockSignals(False)
            self.lbl_roi_metrics.setText("No frames match the active spin filter.")
            if mode == "sum":
                pair_lbl = "uu/dd" if is_4ch else "u/d"
                self._set_frame_info(f"No matching {pair_lbl} frame pairs found to sum.", tone="warning")
            elif mode == "sum_sf":
                self._set_frame_info("No matching ud/du frame pairs found to sum.", tone="warning")
            else:
                self._set_frame_info(
                    f"No frames match spin filter '{self.combo_spin_filter.currentText()}'.",
                    tone="warning",
                )
            return

        n_filt = len(self._filtered_indices)
        self.slider_step.blockSignals(True)
        self.spin_step.blockSignals(True)
        self.slider_step.setRange(0, max(0, n_filt - 1))
        self.spin_step.setRange(0, max(0, n_filt - 1))

        if reset_pos or self._current_filtered_pos >= n_filt:
            self._current_filtered_pos = 0
        else:
            cur_raw = self._current_frame_idx
            th_var = self.scan_data.variables.get("th")
            th_arr = (
                np.asarray(th_var.data, dtype=float)
                if th_var is not None and 0 <= cur_raw < len(th_var.data)
                else None
            )
            cur_th = float(th_arr[cur_raw]) if (th_arr is not None and np.isfinite(th_arr[cur_raw])) else None
            best_pos = 0
            best_key = (float("inf"), float("inf"))
            for pos, raw_idx in enumerate(self._filtered_indices):
                th_dist = (
                    abs(float(th_arr[raw_idx]) - cur_th)
                    if (cur_th is not None and th_arr is not None and raw_idx < len(th_arr) and np.isfinite(th_arr[raw_idx]))
                    else 0.0
                )
                key = (th_dist, float(abs(raw_idx - cur_raw)))
                if key < best_key:
                    best_key = key
                    best_pos = pos
            self._current_filtered_pos = best_pos

        self.slider_step.setValue(self._current_filtered_pos)
        self.spin_step.setValue(self._current_filtered_pos)
        self.slider_step.blockSignals(False)
        self.spin_step.blockSignals(False)

        raw_idx = self._filtered_indices[self._current_filtered_pos]
        if defer_if_hidden and not self.isVisible():
            self._current_frame_idx = raw_idx
            self._frame_data = None
            self._frame_total_counts = None
            self._frame_dirty = True
            return
        self._load_frame(raw_idx)

    def _source_paths(self) -> list[str]:
        own = [self.scan_data.file_path] if self.scan_data is not None and self.scan_data.file_path else []
        return own + list(self.session_source_paths())

    def _default_export_name(self, kind: str, suffix: str = ".png") -> str:
        stem = Path(self.scan_data.file_path).stem if self.scan_data is not None and self.scan_data.file_path else "scan"
        if kind == "frame":
            partner = self._paired_frames.get(self._current_frame_idx) if self.combo_spin_filter.currentData() == "sum" else None
            if partner is not None:
                return f"{stem}_frame{self._current_frame_idx:04d}_{partner:04d}_sum{suffix}"
            return f"{stem}_{kind}{self._current_frame_idx:04d}{suffix}"
        if suffix != ".png":
            return f"{stem}_frame{self._current_frame_idx:04d}_{kind}{suffix}"
        return f"{stem}_{kind}{suffix}"

    def export_image(self) -> Path | None:
        """Save the displayed frame (with ROI box) as PNG or SVG."""
        if self._current_frame_data is None:
            QMessageBox.information(self, "No Data", "No detector frame to export.")
            return None
        return export_plot_image(self, self.plot_2d.getPlotItem(), self._default_export_name("frame"),
                                 self._source_paths(), "Export Detector Frame Image")

    def set_theme(self, is_dark: bool) -> None:
        """Update styling for dark / light mode."""
        self.is_dark_mode = is_dark
        play_icon_name = "pause" if self._play_timer.isActive() else "play"
        self.btn_play.setIcon(icons.get_icon(play_icon_name, is_dark=is_dark))
        self.btn_prev.setIcon(icons.get_icon("chevron_left", is_dark=is_dark))
        self.btn_next.setIcon(icons.get_icon("chevron_right", is_dark=is_dark))
        self.btn_apply_roi.setIcon(icons.get_icon("chart", is_dark=is_dark))
        self.btn_auto_fit.setIcon(icons.get_icon("sparkles", is_dark=is_dark))
        self.btn_reset_roi.setIcon(icons.get_icon("refresh_cw", is_dark=is_dark))
        self.btn_img_pan.setIcon(icons.get_icon("hand", is_dark=is_dark))
        self.btn_img_box_zoom.setIcon(icons.get_icon("box_select", is_dark=is_dark))
        self.btn_img_zoom_in.setIcon(icons.get_icon("zoom_in", is_dark=is_dark))
        self.btn_img_zoom_out.setIcon(icons.get_icon("zoom_out", is_dark=is_dark))
        self.btn_img_reset.setIcon(icons.get_icon("maximize", is_dark=is_dark))
        self.btn_img_export.setIcon(icons.get_icon("download", is_dark=is_dark))

        self._apply_semantic_styles()
        font_pt = getattr(self, "_plot_font_size", None)
        apply_plot_theme(self.plot_2d, is_dark, font_size_pt=font_pt)
        apply_plot_theme(self.plot_x_cut, is_dark, font_size_pt=font_pt)
        apply_plot_theme(self.plot_y_cut, is_dark, font_size_pt=font_pt)
        self._apply_profile_labels()
        self._style_colorbar()
        self._refresh_current_frame()

    def set_plot_font_size(self, size_pt: float) -> None:
        """Apply consistent axis & tick font size to detector plots and colorbar."""
        self._plot_font_size = float(size_pt)
        for p in (self.plot_2d, self.plot_x_cut, self.plot_y_cut):
            apply_plot_font_size(p, self.is_dark_mode, self._plot_font_size)
        self._apply_profile_labels()
        self._style_colorbar()

    def _set_img_mouse_mode_pan(self) -> None:
        self.btn_img_pan.setChecked(True)
        self.plot_2d.getViewBox().setMouseMode(pg.ViewBox.PanMode)

    def _set_img_mouse_mode_box_zoom(self) -> None:
        self.btn_img_box_zoom.setChecked(True)
        self.plot_2d.getViewBox().setMouseMode(pg.ViewBox.RectMode)

    def _img_zoom_in(self) -> None:
        self.plot_2d.getViewBox().scaleBy((0.7, 0.7))

    def _img_zoom_out(self) -> None:
        self.plot_2d.getViewBox().scaleBy((1.4, 1.4))

    def _img_reset_view(self) -> None:
        self.plot_2d.autoRange()

    def _on_mouse_moved_2d(self, pos: Any) -> None:
        if self._current_frame_data is None:
            return
        vb = self.plot_2d.getViewBox()
        if vb.sceneBoundingRect().contains(pos):
            pt = vb.mapSceneToView(pos)
            x = int(np.floor(pt.x()))
            y = int(np.floor(pt.y()))
            ny, nx = self._current_frame_data.shape
            if 0 <= x < nx and 0 <= y < ny:
                val = self._current_frame_data[y, x]
                self.lbl_img_coords.setText(f"Pixel: (X: {x:4d}, Y: {y:4d})  |  Counts: {int(val):8,d}")
            else:
                self.lbl_img_coords.setText("Pixel: (X: ----, Y: ----)  |  Counts: --------")
        else:
            self.lbl_img_coords.setText("Pixel: (X: ----, Y: ----)  |  Counts: --------")

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setIcon(icons.get_icon("play", is_dark=self.is_dark_mode))
        else:
            self._play_timer.start()
            self.btn_play.setIcon(icons.get_icon("pause", is_dark=self.is_dark_mode))

    def _step_forward(self) -> None:
        if not self._filtered_indices:
            return
        nxt = (self._current_filtered_pos + 1) % len(self._filtered_indices)
        self.spin_step.setValue(nxt)

    def _step_backward(self) -> None:
        if not self._filtered_indices:
            return
        prev = (self._current_filtered_pos - 1) % len(self._filtered_indices)
        self.spin_step.setValue(prev)

    def _on_step_spin_changed(self, val: int) -> None:
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(val)
        self.slider_step.blockSignals(False)
        self._current_filtered_pos = val
        if 0 <= val < len(self._filtered_indices):
            self._load_frame(self._filtered_indices[val])

    def _on_slider_changed(self, val: int) -> None:
        self.spin_step.blockSignals(True)
        self.spin_step.setValue(val)
        self.spin_step.blockSignals(False)
        self._current_filtered_pos = val
        if not (0 <= val < len(self._filtered_indices)):
            return
        if self.slider_step.isSliderDown():
            self._pending_slider_pos = val
            if not self._slider_coalesce_timer.isActive():
                self._slider_coalesce_timer.start()
        else:
            self._slider_coalesce_timer.stop()
            self._pending_slider_pos = None
            self._load_frame(self._filtered_indices[val])

    def _flush_pending_slider_pos(self) -> None:
        pos = self._pending_slider_pos
        self._pending_slider_pos = None
        if pos is not None and 0 <= pos < len(self._filtered_indices):
            self._load_frame(self._filtered_indices[pos])

    def _on_cmap_changed(self, cmap_name: str) -> None:
        self._loaded_cmap_name = cmap_name
        cm = get_safe_colormap(cmap_name)
        self.colorbar.setColorMap(cm)
        self.img_item.setColorMap(cm)

    def _on_lock_levels_toggled(self, checked: bool) -> None:
        if not checked:
            self._auto_level_image()

    def _compute_auto_levels(self, img_display: np.ndarray) -> tuple[float, float]:
        if img_display.size == 0:
            return (0.0, 1.0)
        lo = float(np.min(img_display))
        hi = float(np.max(img_display))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            finite = img_display[np.isfinite(img_display)]
            if finite.size == 0:
                return (0.0, 1.0)
            lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1.0
        return (lo, hi)

    def _auto_level_image(self) -> None:
        frame = self._current_frame_data
        if frame is None:
            return
        is_log = self.chk_log_img.isChecked()
        img_src = frame.T
        if is_log:
            img_display = img_src.astype(np.float32, copy=True)
            np.maximum(img_display, 1.0, out=img_display)
            np.log10(img_display, out=img_display)
        else:
            img_display = img_src
        lo, hi = self._compute_auto_levels(img_display)
        self.img_item.setLevels((lo, hi))
        self.colorbar.setLevels((lo, hi), update_items=False)
        self._levels_log_mode = is_log
        self._has_valid_levels = True

    def _on_profile_log_toggled(self) -> None:
        if self._frame_dirty or self._frame_data is None:
            return
        x0, x1, y0, y1 = self._get_current_roi_bounds()
        self._update_profiles_and_counts(x0, x1, y0, y1, total_counts=self._frame_total_counts)

    def _toggle_roi_visibility(self, visible: bool) -> None:
        if self._roi_rect_item is not None:
            self._roi_rect_item.setVisible(visible)
        if self._bkg_roi_rect_item is not None:
            bkg_on = bool(self.scan_data is not None and self.scan_data.reduction_params.subtract_background)
            self._bkg_roi_rect_item.setVisible(visible and bkg_on)

    def _refresh_current_frame(self) -> None:
        if self._frame_dirty or self._frame_data is None:
            return
        self._render_current_frame(total_counts=self._frame_total_counts)

    def _get_current_roi_bounds(self) -> tuple[float, float, float, float]:
        if self._roi_rect_item is None:
            return (0.0, 1024.0, 0.0, 1024.0)
        pos = self._roi_rect_item.pos()
        size = self._roi_rect_item.size()
        x0 = float(pos.x())
        x1 = float(pos.x() + size.x())
        y0 = float(pos.y())
        y1 = float(pos.y() + size.y())
        return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    def _sync_spinboxes_from_bounds(self, x0: float, x1: float, y0: float, y1: float) -> None:
        nx, ny = self._detector_nx(), self._detector_ny()
        self._updating_roi_internally = True
        self.spin_x0.setValue(max(0, min(nx - 1, int(round(x0)))))
        self.spin_x1.setValue(max(1, min(nx, int(round(x1)))))
        self.spin_y0.setValue(max(0, min(ny - 1, int(round(y0)))))
        self.spin_y1.setValue(max(1, min(ny, int(round(y1)))))
        self._updating_roi_internally = False

    def _on_roi_region_changed(self) -> None:
        """Fired continuously while dragging or resizing RectROI."""
        if self._updating_roi_internally:
            return

        if self._auto_fit_active:
            self._auto_fit_active = False
            self._per_frame_rois = None
            self._per_frame_counts = None
            self._set_roi_status("Manual ROI active. Drag box or click 'Auto-Fit ROI'.", tone="muted")

        x0, x1, y0, y1 = self._get_current_roi_bounds()
        self._sync_spinboxes_from_bounds(x0, x1, y0, y1)
        self._sync_bkg_geometry_to_signal(x0, x1, y0, y1)
        self._update_profiles_and_counts(x0, x1, y0, y1)

    def _on_spin_roi_changed(self) -> None:
        """Fired when user manually edits numeric ROI spinboxes."""
        if self._updating_roi_internally or self._roi_rect_item is None:
            return

        if self._auto_fit_active:
            self._auto_fit_active = False
            self._per_frame_rois = None
            self._per_frame_counts = None
            self._set_roi_status("Manual ROI active. Drag box or click 'Auto-Fit ROI'.", tone="muted")

        x0 = float(self.spin_x0.value())
        x1 = float(self.spin_x1.value())
        y0 = float(self.spin_y0.value())
        y1 = float(self.spin_y1.value())

        min_x = min(x0, x1)
        size_x = max(1.0, abs(x1 - x0))
        min_y = min(y0, y1)
        size_y = max(1.0, abs(y1 - y0))

        self._updating_roi_internally = True
        self._roi_rect_item.setPos([min_x, min_y])
        self._roi_rect_item.setSize([size_x, size_y])
        self._updating_roi_internally = False

        self._sync_bkg_geometry_to_signal(min_x, min_x + size_x, min_y, min_y + size_y)
        self._update_profiles_and_counts(min_x, min_x + size_x, min_y, min_y + size_y)

    def _reset_to_file_roi(self) -> None:
        """Reset ROI to the default file detector ROI."""
        if self.scan_data is None or not self.scan_data.has_detector_2d or self.scan_data.detector_shape is None:
            return
        self._auto_fit_active = False
        self._per_frame_rois = None
        self._per_frame_counts = None

        initial_roi = self.scan_data.detector_roi or (354.0, 382.0, 285.0, 743.0)
        x0, x1, y0, y1 = initial_roi
        min_x = min(x0, x1)
        size_x = max(1.0, abs(x1 - x0))
        min_y = min(y0, y1)
        size_y = max(1.0, abs(y1 - y0))

        if self._roi_rect_item is not None:
            self._updating_roi_internally = True
            self._roi_rect_item.setPos([min_x, min_y])
            self._roi_rect_item.setSize([size_x, size_y])
            self._updating_roi_internally = False

        self._sync_spinboxes_from_bounds(min_x, min_x + size_x, min_y, min_y + size_y)
        self._sync_bkg_geometry_to_signal(min_x, min_x + size_x, min_y, min_y + size_y)
        self._apply_roi_to_scan_chart()
        self._set_roi_status("Reset to default file ROI.", tone="muted")

    # ------------------------------------------------------------------ Background ROI (freely resizable)
    def _detector_nx(self) -> int:
        if self.scan_data is not None and self.scan_data.detector_shape is not None:
            return int(self.scan_data.detector_shape[1])
        return 1024

    def _detector_ny(self) -> int:
        if self.scan_data is not None and self.scan_data.detector_shape is not None:
            return int(self.scan_data.detector_shape[2])
        return 1024

    def _get_current_bkg_bounds(self) -> tuple[float, float, float, float]:
        if self._bkg_roi_rect_item is None:
            sx0, sx1, sy0, sy1 = self._get_current_roi_bounds()
            bx0, bx1 = default_bkg_x_bounds(sx0, sx1, nx=self._detector_nx())
            return (bx0, bx1, sy0, sy1)
        pos = self._bkg_roi_rect_item.pos()
        size = self._bkg_roi_rect_item.size()
        x0, x1 = float(pos.x()), float(pos.x() + size.x())
        y0, y1 = float(pos.y()), float(pos.y() + size.y())
        return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    def _sync_bkg_spinboxes(self, bx0: float, bx1: float, by0: float, by1: float) -> None:
        nx, ny = self._detector_nx(), self._detector_ny()
        self._updating_bkg_internally = True
        self.spin_bkg_x0.setValue(max(0, min(nx - 1, int(round(min(bx0, bx1))))))
        self.spin_bkg_x1.setValue(max(1, min(nx, int(round(max(bx0, bx1))))))
        self.spin_bkg_y0.setValue(max(0, min(ny - 1, int(round(min(by0, by1))))))
        self.spin_bkg_y1.setValue(max(1, min(ny, int(round(max(by0, by1))))))
        self._updating_bkg_internally = False

    def _sync_bkg_geometry_to_signal(self, sx0: float, sx1: float, sy0: float, sy1: float) -> None:
        """Initialize BKG ROI from Signal ROI only if unset; preserve user-resized BKG ROI."""
        if self.scan_data is None or self._bkg_roi_rect_item is None:
            return
        nx, ny = self._detector_nx(), self._detector_ny()
        params = self.scan_data.reduction_params
        if params.bkg_roi_bounds is None:
            if params.bkg_x_bounds is None:
                bx0, bx1 = default_bkg_x_bounds(sx0, sx1, nx=nx)
            else:
                bx0, bx1 = params.bkg_x_bounds
            by0, by1 = min(sy0, sy1), max(sy0, sy1)
            params.bkg_roi_bounds = (float(bx0), float(bx1), float(by0), float(by1))
            params.bkg_x_bounds = (float(bx0), float(bx1))
        else:
            bx0, bx1, by0, by1 = params.bkg_roi_bounds
            bx0, bx1 = max(0.0, min(float(nx), float(bx0))), max(0.0, min(float(nx), float(bx1)))
            by0, by1 = max(0.0, min(float(ny), float(by0))), max(0.0, min(float(ny), float(by1)))
            if bx1 <= bx0:
                bx1 = min(float(nx), bx0 + 1.0)
            if by1 <= by0:
                by1 = min(float(ny), by0 + 1.0)
            params.bkg_roi_bounds = (bx0, bx1, by0, by1)
            params.bkg_x_bounds = (bx0, bx1)

        self._updating_bkg_internally = True
        self._bkg_roi_rect_item.setPos([bx0, by0])
        self._bkg_roi_rect_item.setSize([max(1.0, bx1 - bx0), max(1.0, by1 - by0)])
        self._updating_bkg_internally = False
        self._sync_bkg_spinboxes(bx0, bx1, by0, by1)

    def _on_bkg_toggled(self, checked: bool) -> None:
        if self._updating_bkg_internally or self.scan_data is None:
            return
        self.scan_data.reduction_params.subtract_background = bool(checked)
        self.scan_data.working_bkg_counts = None
        if self._bkg_roi_rect_item is not None:
            self._bkg_roi_rect_item.setVisible(bool(checked) and self.chk_show_roi.isChecked())
        x0, x1, y0, y1 = self._get_current_roi_bounds()
        if self._frame_data is not None:
            self._update_profiles_and_counts(x0, x1, y0, y1)
        else:
            self._refresh_bkg_metrics(x0, x1, y0, y1)
        self.bkg_roi_changed.emit(self.scan_data.file_path)

    def _on_bkg_roi_dragged(self) -> None:
        """Free drag or resize of the cyan BKG ROI (same behavior as the yellow Signal ROI)."""
        if self._updating_bkg_internally or self.scan_data is None or self._bkg_roi_rect_item is None:
            return
        sx0, sx1, sy0, sy1 = self._get_current_roi_bounds()
        nx, ny = float(self._detector_nx()), float(self._detector_ny())
        bx0, bx1, by0, by1 = self._get_current_bkg_bounds()
        bx0 = max(0.0, min(nx - 1.0, bx0))
        bx1 = max(bx0 + 1.0, min(nx, bx1))
        by0 = max(0.0, min(ny - 1.0, by0))
        by1 = max(by0 + 1.0, min(ny, by1))

        self._sync_bkg_spinboxes(bx0, bx1, by0, by1)
        self.scan_data.reduction_params.bkg_roi_bounds = (bx0, bx1, by0, by1)
        self.scan_data.reduction_params.bkg_x_bounds = (bx0, bx1)
        self.scan_data.working_bkg_counts = None
        if self._frame_data is not None:
            self._update_profiles_and_counts(sx0, sx1, sy0, sy1)
        else:
            self._refresh_bkg_metrics(sx0, sx1, sy0, sy1)
        # Debounce full-scan HDF5 re-integration while dragging; flushed immediately on release.
        self._bkg_emit_timer.start()

    def _flush_bkg_roi_changed(self) -> None:
        self._bkg_emit_timer.stop()
        if self.scan_data is not None:
            self.bkg_roi_changed.emit(self.scan_data.file_path)

    def _on_bkg_spin_changed(self, _value: int = 0) -> None:
        if self._updating_bkg_internally or self.scan_data is None or self._bkg_roi_rect_item is None:
            return
        sx0, sx1, sy0, sy1 = self._get_current_roi_bounds()
        x0 = float(self.spin_bkg_x0.value())
        x1 = float(self.spin_bkg_x1.value())
        y0 = float(self.spin_bkg_y0.value())
        y1 = float(self.spin_bkg_y1.value())
        bx0, bx1 = min(x0, x1), max(x0, x1)
        by0, by1 = min(y0, y1), max(y0, y1)
        size_x = max(1.0, bx1 - bx0)
        size_y = max(1.0, by1 - by0)
        bx1 = bx0 + size_x
        by1 = by0 + size_y

        self._updating_bkg_internally = True
        self._bkg_roi_rect_item.setPos([bx0, by0])
        self._bkg_roi_rect_item.setSize([size_x, size_y])
        self._updating_bkg_internally = False

        self.scan_data.reduction_params.bkg_roi_bounds = (bx0, bx1, by0, by1)
        self.scan_data.reduction_params.bkg_x_bounds = (bx0, bx1)
        self.scan_data.working_bkg_counts = None
        if self._frame_data is not None:
            self._update_profiles_and_counts(sx0, sx1, sy0, sy1)
        else:
            self._refresh_bkg_metrics(sx0, sx1, sy0, sy1)
        self._bkg_emit_timer.stop()
        self.bkg_roi_changed.emit(self.scan_data.file_path)

    def _reset_bkg_to_default(self) -> None:
        if self.scan_data is None or self._bkg_roi_rect_item is None:
            return
        sx0, sx1, sy0, sy1 = self._get_current_roi_bounds()
        nx = self._detector_nx()
        bx0, bx1 = default_bkg_x_bounds(sx0, sx1, nx=nx)
        by0, by1 = min(sy0, sy1), max(sy0, sy1)
        self.scan_data.reduction_params.bkg_x_bounds = (bx0, bx1)
        self.scan_data.reduction_params.bkg_roi_bounds = (bx0, bx1, by0, by1)
        self.scan_data.working_bkg_counts = None
        self._sync_bkg_geometry_to_signal(sx0, sx1, sy0, sy1)
        if self._frame_data is not None:
            self._update_profiles_and_counts(sx0, sx1, sy0, sy1)
        else:
            self._refresh_bkg_metrics(sx0, sx1, sy0, sy1)
        self.bkg_roi_changed.emit(self.scan_data.file_path)

    def sync_from_scan(self) -> None:
        """Refresh BKG ROI controls & overlay from ``scan_data.reduction_params`` (e.g. toggled in Scan Charts)."""
        if self.scan_data is None or self._bkg_roi_rect_item is None:
            return
        params = self.scan_data.reduction_params
        sx0, sx1, sy0, sy1 = self._get_current_roi_bounds()
        self._sync_bkg_geometry_to_signal(sx0, sx1, sy0, sy1)
        self._updating_bkg_internally = True
        self.chk_enable_bkg.setChecked(bool(params.subtract_background))
        self._updating_bkg_internally = False
        self._bkg_roi_rect_item.setVisible(bool(params.subtract_background) and self.chk_show_roi.isChecked())
        if self._frame_data is not None:
            self._update_profiles_and_counts(sx0, sx1, sy0, sy1)
        else:
            self._refresh_bkg_metrics(sx0, sx1, sy0, sy1)

    def _refresh_bkg_metrics(self, sx0: float, sx1: float, sy0: float, sy1: float) -> None:
        if self.scan_data is None:
            return
        params = self.scan_data.reduction_params
        if not params.subtract_background:
            self._set_bkg_metrics("BKG ROI inactive (enable to subtract background in Scan Charts).", tone="muted")
            return
        nx, ny = self._detector_nx(), self._detector_ny()
        sig_roi = (sx0, sx1, sy0, sy1)
        bx0, bx1, by0, by1 = resolve_bkg_roi(sig_roi, params.bkg_roi_bounds, params.bkg_x_bounds, nx, ny)
        bkg_roi = (float(bx0), float(bx1), float(by0), float(by1))
        overlap = rois_overlap_2d(sig_roi, bkg_roi, nx=nx, ny=ny)
        try:
            area_k = roi_area_ratio(sig_roi, bkg_roi, nx, ny)
            k_txt = f" | area scale k={area_k:.3g}" if abs(area_k - 1.0) > 1e-4 else " | k=1"
        except ValueError:
            k_txt = " | empty BKG"
        _, _, isy0, isy1 = pixel_bounds(sig_roi, nx, ny)
        y_note = " (Y differs from signal)" if (by0, by1) != (isy0, isy1) else ""
        if self._frame_data is not None:
            bkg_cnt, _, _ = integrate_roi_2d(self._frame_data, bkg_roi)
            count_txt = f"BKG Frame Counts: <b>{bkg_cnt:,.0f}</b> (X [{bx0}..{bx1}], Y [{by0}..{by1}]{k_txt}){y_note}"
        else:
            count_txt = f"BKG X [{bx0}..{bx1}], Y [{by0}..{by1}]{k_txt}{y_note}"
        if overlap:
            self._set_bkg_metrics(f"⚠ BKG ROI overlaps Signal ROI! {count_txt}", tone="warning", bold=True)
        else:
            self._set_bkg_metrics(count_txt, tone="cyan")

    def _current_roi_record(self):
        shape = self.scan_data.detector_shape
        tracked = self._auto_fit_active and self._per_frame_rois is not None
        bounds = tuple(tuple(r) for r in self._per_frame_rois) if tracked else (tuple(self._get_current_roi_bounds()),)
        return ROIRecord("tracked" if tracked else "fixed", (shape[2], shape[1]), shape[0], bounds, self.scan_data.file_path)

    def _emit_roi(self, counts, bounds):
        self.scan_data.working_roi_record = self._current_roi_record()
        self.scan_data.working_detector_roi = tuple(bounds)
        self.roi_applied.emit(counts, bounds)

    def _save_roi_definition(self):
        if self.scan_data is None or not self.scan_data.has_detector_2d:
            return
        stem = Path(self.scan_data.file_path).stem if self.scan_data.file_path else "scan"
        try:
            target = ask_output_path(
                self,
                "Save ROI Definition",
                f"{stem}.roi.json",
                "ROI definitions (*.json)",
                self._source_paths(),
            )
            if target is None:
                return
            save_roi(target, self._current_roi_record(), source_paths=self._source_paths(), overwrite=True)
        except (ValueError, OSError, TypeError) as error:
            QMessageBox.warning(self, "ROI not saved", str(error))
            return
        self._set_roi_status("ROI definition saved separately; measurement file unchanged.", tone="success")

    def _load_roi_definition(self):
        if self.scan_data is None or not self.scan_data.has_detector_2d:
            return
        start_dir = resolve_dialog_directory(self, prefer_export=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load ROI into this scan",
            str(start_dir) if start_dir is not None else "",
            "ROI definitions (*.json)",
        )
        if not path:
            return
        record_export_directory(self, Path(path).parent)
        try:
            record = load_roi(path)
            record.validate_scan(self.scan_data.detector_shape, self.scan_data.file_path)
        except (ValueError, OSError, TypeError) as error:
            QMessageBox.warning(self, "ROI not loaded", str(error))
            return
        # Stage only: users review the overlay before applying it to the chart.
        self._auto_fit_active = record.mode == "tracked"
        self._per_frame_rois = list(record.bounds) if self._auto_fit_active else None
        self._per_frame_counts = None
        if self._auto_fit_active:
            self._per_frame_counts = self.reader.compute_per_frame_scan_roi(self._per_frame_rois)
        bounds = record.bounds[min(self._current_frame_idx, len(record.bounds)-1)]
        x0, x1, y0, y1 = bounds
        self._updating_roi_internally = True
        self._roi_rect_item.setPos([min(x0, x1), min(y0, y1)])
        self._roi_rect_item.setSize([abs(x1-x0), abs(y1-y0)])
        self._updating_roi_internally = False
        self._sync_spinboxes_from_bounds(*bounds)
        self._sync_bkg_geometry_to_signal(*bounds)
        self._update_profiles_and_counts(*bounds)
        self._set_roi_status("Loaded into this scan only. Review for drift, then Apply ROI to Scan Chart.", tone="info")

    def _apply_roi_to_scan_chart(self) -> None:
        """Compute full scan integration for the current ROI and emit roi_applied."""
        if self.reader is None or self.scan_data is None:
            return

        try:
            self._current_roi_record()
        except (ValueError, TypeError) as error:
            QMessageBox.warning(self, "Invalid ROI", str(error))
            return
        if self._auto_fit_active and self._per_frame_counts is not None and self._per_frame_rois is not None:
            roi_counts = self._per_frame_counts
            cur_roi = self._per_frame_rois[self._current_frame_idx] if 0 <= self._current_frame_idx < len(self._per_frame_rois) else self._get_current_roi_bounds()
            self._emit_roi(roi_counts, cur_roi)
            self._set_roi_status(
                f"Auto-Fit ROI ({len(self._per_frame_rois)} frames) applied to Scan Chart!",
                tone="success",
                bold=True,
            )
            return

        x0, x1, y0, y1 = self._get_current_roi_bounds()
        self._set_roi_status("Recalculating scan points for ROI...", tone="info")

        roi_bounds = (x0, x1, y0, y1)
        roi_counts = self.reader.compute_full_scan_roi(roi_bounds)

        if roi_counts is not None:
            # Emit signal for MainWindow / ScanPlotView
            self._emit_roi(roi_counts, roi_bounds)
            self._set_roi_status(
                f"ROI applied to Scan Chart! (X: [{x0:.0f}..{x1:.0f}], Y: [{y0:.0f}..{y1:.0f}])",
                tone="success",
                bold=True,
            )
        else:
            self._set_roi_status("Failed to calculate ROI curve.", tone="error", bold=True)

    def _on_auto_fit_clicked(self) -> None:
        """Automatically adjust ROI to center on reflection peak across all frames."""
        if self.reader is None or self.scan_data is None:
            return

        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        self._set_roi_status("Auto-fitting ROI across all scan frames...", tone="info", bold=True)
        QApplication.processEvents()

        try:
            initial_roi = self._get_current_roi_bounds()
            if initial_roi[1] <= initial_roi[0] or initial_roi[3] <= initial_roi[2]:
                initial_roi = self.scan_data.detector_roi or (354.0, 382.0, 285.0, 743.0)

            result = self.reader.auto_fit_detector_rois(initial_roi=initial_roi)
        finally:
            QApplication.restoreOverrideCursor()

        if result is None:
            self._set_roi_status("Auto-fit failed: detector data unavailable.", tone="error", bold=True)
            return

        rois, counts = result
        self._per_frame_rois = rois
        self._per_frame_counts = counts
        self._auto_fit_active = True

        # Update current frame displayed ROI box
        if 0 <= self._current_frame_idx < len(rois):
            cur_roi = rois[self._current_frame_idx]
            x0, x1, y0, y1 = cur_roi
            min_x = min(x0, x1)
            size_x = max(1.0, abs(x1 - x0))
            min_y = min(y0, y1)
            size_y = max(1.0, abs(y1 - y0))

            if self._roi_rect_item is not None:
                self._updating_roi_internally = True
                self._roi_rect_item.setPos([min_x, min_y])
                self._roi_rect_item.setSize([size_x, size_y])
                self._updating_roi_internally = False

            self._sync_spinboxes_from_bounds(min_x, min_x + size_x, min_y, min_y + size_y)
            self._sync_bkg_geometry_to_signal(min_x, min_x + size_x, min_y, min_y + size_y)
            self._update_profiles_and_counts(min_x, min_x + size_x, min_y, min_y + size_y)

        centers = [(r[0] + r[1]) / 2.0 for r in rois]
        mean_c = float(np.mean(centers))
        std_c = float(np.std(centers))
        self._set_roi_status(
            f"Auto-Fit active: {len(rois)} frames tracked (Peak X: {mean_c:.1f} ± {std_c:.1f} px). Applied to Scan Chart! Counting intervals exclude tracking uncertainty.",
            tone="success",
            bold=True,
        )

        # Automatically apply to scan chart
        cur_roi = rois[self._current_frame_idx] if 0 <= self._current_frame_idx < len(rois) else initial_roi
        self._emit_roi(counts, cur_roi)

    def _profile_table(self, axis: str) -> tuple[list[str], list[str], list[tuple[Any, ...]]]:
        """Build (header, columns, rows) for the active X or Y detector ROI profile (always linear)."""
        axis_l = str(axis).strip().lower()
        cut = self._last_x_cut if axis_l == "x" else self._last_y_cut
        if cut is None or len(cut["coords"]) == 0:
            raise ValueError(f"No {axis_l.upper()}-cut profile data is currently loaded.")

        coords = np.asarray(cut["coords"], dtype=int)
        counts = np.asarray(cut["counts"], dtype=float)
        uncert = np.sqrt(np.maximum(counts, 0.0))
        ix0, ix1, iy0, iy1 = cut["roi_bounds"]
        src = self.scan_data.file_path if self.scan_data is not None else ""
        partner = self._paired_frames.get(self._current_frame_idx) if self.combo_spin_filter.currentData() == "sum" else None
        frame_desc = (
            f"Frames {self._current_frame_idx} + {partner} (summed)"
            if partner is not None
            else f"Frame {self._current_frame_idx}"
        )
        spin_desc = self.combo_spin_filter.currentText()
        th_val = (
            float(self.scan_data.variables["th"].data[self._current_frame_idx])
            if self.scan_data is not None and "th" in self.scan_data.variables
            and self._current_frame_idx < len(self.scan_data.variables["th"].data)
            else None
        )
        tth_val = (
            float(self.scan_data.variables["tth"].data[self._current_frame_idx])
            if self.scan_data is not None and "tth" in self.scan_data.variables
            and self._current_frame_idx < len(self.scan_data.variables["tth"].data)
            else None
        )
        kind_title = "Horizontal (X) ROI profile" if axis_l == "x" else "Vertical (Y) ROI profile"
        header = [
            f"Detector Image {kind_title} (linear summed counts).",
            f"Source: {src}",
            f"{frame_desc}; Spin filter: {spin_desc}",
        ]
        if th_val is not None or tth_val is not None:
            ang_parts = []
            if th_val is not None:
                ang_parts.append(f"theta = {th_val:.6g} deg")
            if tth_val is not None:
                ang_parts.append(f"2theta = {tth_val:.6g} deg")
            header.append("Angles: " + ", ".join(ang_parts))
        header.append(f"Signal ROI pixel bounds: X=[{ix0}, {ix1}), Y=[{iy0}, {iy1})")
        if cut.get("bkg_bounds") is not None:
            bx0, bx1, by0, by1 = cut["bkg_bounds"]
            header.append(f"Background ROI pixel bounds: X=[{bx0}, {bx1}), Y=[{by0}, {by1})")
        header.append("StdUncertainty is Poisson 1-sigma (sqrt(Counts)). Log Y display does not modify exported values.")
        col_coord = "XPixel" if axis_l == "x" else "YPixel"
        columns = [col_coord, "Counts", "StdUncertainty"]
        rows = [(int(px), float(val), float(err)) for px, val, err in zip(coords, counts, uncert)]
        return header, columns, rows

    def format_profile_tsv(self, axis: str) -> str:
        """Format the active X or Y detector profile as TSV text with '#' metadata header."""
        header, columns, rows = self._profile_table(axis)
        lines = [_header_line(f"pySAview export, {datetime.now().isoformat(timespec='seconds')}")]
        lines.extend(_header_line(h) for h in header)
        lines.append("\t".join(_field(c) for c in columns))
        for row in rows:
            lines.append("\t".join(_field(v) for v in row))
        return "\n".join(lines) + "\n"

    def export_profile(self, axis: str) -> Path | None:
        """Save the active horizontal ('x') or vertical ('y') ROI profile as tab-delimited text."""
        axis_l = str(axis).strip().lower()
        try:
            header, columns, rows = self._profile_table(axis_l)
        except ValueError as error:
            QMessageBox.information(self, "No Data", str(error))
            return None
        kind = "xcut" if axis_l == "x" else "ycut"
        title = "Export Horizontal Profile (TSV)" if axis_l == "x" else "Export Vertical Profile (TSV)"
        try:
            target = ask_output_path(
                self,
                title,
                self._default_export_name(kind, ".tsv"),
                TABLE_FILTERS,
                self._source_paths(),
            )
            if target is None:
                return None
            count = write_table(target, header, columns, rows, self._source_paths())
        except Exception as error:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Export Failed", f"Failed to save profile:\n{error}")
            return None
        QMessageBox.information(self, "Export Succeeded", f"Exported {count:,} profile points to {target.name}.")
        return target

    def copy_profile_to_clipboard(self, axis: str) -> bool:
        """Copy the active horizontal ('x') or vertical ('y') ROI profile as TSV to clipboard."""
        axis_l = str(axis).strip().lower()
        try:
            text = self.format_profile_tsv(axis_l)
        except ValueError as error:
            QMessageBox.information(self, "No Data", str(error))
            return False
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        btn = self.btn_copy_x_cut if axis_l == "x" else self.btn_copy_y_cut
        timer = self._copy_x_reset_timer if axis_l == "x" else self._copy_y_reset_timer
        btn.setText("Copied!")
        timer.start()
        return True

    def _update_profiles_and_counts(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        *,
        total_counts: float | None = None,
    ) -> None:
        frame = self._current_frame_data
        if frame is None:
            return

        if total_counts is None:
            total_counts = self._frame_total_counts
        if total_counts is None:
            total_counts = float(np.sum(frame))
        roi_counts, x_profile, y_profile = integrate_roi_2d(frame, (x0, x1, y0, y1))

        pct = (roi_counts / total_counts * 100.0) if total_counts > 0 else 0.0
        roi_text = (
            f"<b>ROI Box:</b> X [{x0:.0f} .. {x1:.0f}], Y [{y0:.0f} .. {y1:.0f}]<br>"
            f"<b>ROI Counts:</b> {roi_counts:,.0f} ({pct:.1f}% of frame)<br>"
            f"<b>Peak in ROI:</b> {np.max(x_profile) if len(x_profile) else 0:.0f} cts"
        )
        self.lbl_roi_metrics.setText(roi_text)
        self._refresh_bkg_metrics(x0, x1, y0, y1)

        # Plot horizontal cut in-place (expand to show both Signal and BKG windows when BKG ROI is active)
        log_x = self.chk_x_cut_log.isChecked()
        if log_x != self._x_cut_log_state:
            self.plot_x_cut.setLogMode(y=log_x)
            self._x_cut_log_state = log_x
        pen_x = "#38bdf8" if self.is_dark_mode else "#0369a1"
        ix0, ix1, iy0, iy1 = pixel_bounds((x0, x1, y0, y1), frame.shape[1], frame.shape[0])
        bkg_on = bool(self.scan_data is not None and self.scan_data.reduction_params.subtract_background)
        if bkg_on and iy1 > iy0:
            bx0, bx1, by0, by1 = resolve_bkg_roi(
                (x0, x1, y0, y1),
                self.scan_data.reduction_params.bkg_roi_bounds,
                self.scan_data.reduction_params.bkg_x_bounds,
                frame.shape[1],
                frame.shape[0],
            )
            pad = max(10, (ix1 - ix0) // 2)
            vx0 = max(0, min(ix0, bx0) - pad)
            vx1 = min(frame.shape[1], max(ix1, bx1) + pad)
            x_coords = np.arange(vx0, vx1)
            wide_prof = np.sum(frame[iy0:iy1, vx0:vx1], axis=0, dtype=float)
            self._last_x_cut = {
                "coords": x_coords.copy(),
                "counts": wide_prof.copy(),
                "roi_bounds": (ix0, ix1, iy0, iy1),
                "bkg_bounds": (bx0, bx1, by0, by1),
            }
            wide_disp = np.where(wide_prof > 0, wide_prof, np.nan) if log_x else wide_prof
            self._x_cut_curve.setData(
                x_coords,
                wide_disp,
                pen=pg.mkPen(pen_x, width=2),
                symbol=None,
                connect="finite",
            )
            if (by0, by1) != (iy0, iy1) and by1 > by0 and bx1 > bx0:
                bkg_prof = np.sum(frame[by0:by1, bx0:bx1], axis=0, dtype=float)
                bkg_disp = np.where(bkg_prof > 0, bkg_prof, np.nan) if log_x else bkg_prof
                self._x_cut_bkg_curve.setData(
                    np.arange(bx0, bx1),
                    bkg_disp,
                    pen=pg.mkPen("#06b6d4", width=2, style=Qt.PenStyle.DashLine),
                    connect="finite",
                )
                self._x_cut_bkg_curve.setVisible(True)
            else:
                self._x_cut_bkg_curve.setVisible(False)
            self._x_cut_sig_band.setRegion([ix0, ix1])
            self._x_cut_bkg_band.setRegion([bx0, bx1])
            self._x_cut_sig_band.setVisible(True)
            self._x_cut_bkg_band.setVisible(True)
        else:
            x_coords = np.arange(ix0, ix1)
            x_arr = np.asarray(x_profile, dtype=float)
            self._last_x_cut = {
                "coords": x_coords.copy(),
                "counts": x_arr.copy(),
                "roi_bounds": (ix0, ix1, iy0, iy1),
                "bkg_bounds": None,
            }
            x_disp = np.where(x_arr > 0, x_arr, np.nan) if log_x else x_arr
            use_sym = "o" if len(x_coords) <= 64 else None
            self._x_cut_curve.setData(
                x_coords,
                x_disp,
                pen=pg.mkPen(pen_x, width=2),
                symbol=use_sym,
                symbolSize=3,
                connect="finite",
            )
            self._x_cut_bkg_curve.setVisible(False)
            self._x_cut_sig_band.setVisible(False)
            self._x_cut_bkg_band.setVisible(False)

        # Plot vertical cut in-place
        log_y = self.chk_y_cut_log.isChecked()
        if log_y != self._y_cut_log_state:
            self.plot_y_cut.setLogMode(y=log_y)
            self._y_cut_log_state = log_y
        pen_y = "#f43f5e" if self.is_dark_mode else "#be123c"
        y_coords = np.arange(iy0, iy1)
        y_arr = np.asarray(y_profile, dtype=float)
        self._last_y_cut = {
            "coords": y_coords.copy(),
            "counts": y_arr.copy(),
            "roi_bounds": (ix0, ix1, iy0, iy1),
            "bkg_bounds": None,
        }
        y_disp = np.where(y_arr > 0, y_arr, np.nan) if log_y else y_arr
        use_y_sym = "o" if len(y_coords) <= 64 else None
        self._y_cut_curve.setData(
            y_coords,
            y_disp,
            pen=pg.mkPen(pen_y, width=2),
            symbol=use_y_sym,
            symbolSize=3,
            connect="finite",
        )

    def _render_current_frame(
        self,
        *,
        raw_combined: np.ndarray | None = None,
        total_counts: float | None = None,
    ) -> None:
        frame = self._frame_data
        if frame is None:
            return

        # In pyqtgraph ImageItem displays array with transposed axis mapping, so raw_combined == frame.T.
        img_src = raw_combined if raw_combined is not None else frame.T
        is_log = self.chk_log_img.isChecked()
        if is_log:
            img_display = img_src.astype(np.float32, copy=True)
            np.maximum(img_display, 1.0, out=img_display)
            np.log10(img_display, out=img_display)
        else:
            img_display = img_src.astype(np.float32, copy=False)

        cmap_name = self.combo_cmap.currentText()
        if cmap_name != self._loaded_cmap_name:
            self._loaded_cmap_name = cmap_name
            cm = get_safe_colormap(cmap_name)
            self.colorbar.setColorMap(cm)
            self.img_item.setColorMap(cm)

        if self.chk_lock_levels.isChecked() and self._has_valid_levels:
            cur_lv = self.colorbar.levels()
            lo, hi = (float(cur_lv[0]), float(cur_lv[1])) if (cur_lv is not None and len(cur_lv) == 2) else self._compute_auto_levels(img_display)
            if is_log != self._levels_log_mode:
                if is_log:
                    lo_t = float(np.log10(max(lo, 1.0)))
                    hi_t = float(np.log10(max(hi, 1.0)))
                else:
                    lo_t = float(10.0 ** np.clip(lo, -12.0, 12.0))
                    hi_t = float(10.0 ** np.clip(hi, -12.0, 12.0))
                if np.isfinite(lo_t) and np.isfinite(hi_t) and hi_t > lo_t:
                    lo, hi = lo_t, hi_t
                else:
                    lo, hi = self._compute_auto_levels(img_display)
                self._levels_log_mode = is_log
        else:
            lo, hi = self._compute_auto_levels(img_display)
            self._levels_log_mode = is_log
            self._has_valid_levels = True

        # Render the 2D image once with final levels, then sync the colorbar axis without re-rendering ImageItem.
        self.img_item.setImage(img_display, autoLevels=False, levels=(lo, hi))
        self.colorbar.setLevels((lo, hi), update_items=False)

        if self._colorbar_log_state != is_log:
            self._style_colorbar()
        x0, x1, y0, y1 = self._get_current_roi_bounds()
        self._update_profiles_and_counts(x0, x1, y0, y1, total_counts=total_counts)

    def _load_frame(self, frame_idx: int) -> None:
        if self.reader is None or self.scan_data is None:
            return

        self._frame_dirty = False
        self._current_frame_idx = frame_idx
        mode = str(self.combo_spin_filter.currentData() or "all")
        partner_idx = self._paired_frames.get(frame_idx) if mode in ("sum", "sum_sf") else None
        try:
            raw_frame = self._read_cached_frame(frame_idx)
            partner_raw = self._read_cached_frame(partner_idx) if partner_idx is not None else None
        except Exception:
            raw_frame = None
            partner_raw = None

        if raw_frame is None or (partner_idx is not None and partner_raw is None):
            return

        if partner_raw is not None:
            raw_combined = np.asarray(raw_frame, dtype=np.float32) + np.asarray(partner_raw, dtype=np.float32)
        else:
            raw_combined = np.asarray(raw_frame)

        # Rotate 90 degrees clockwise and mirror horizontally:
        # np.fliplr(np.rot90(raw_combined, -1)) is identical to raw_combined.T (zero-copy view).
        frame = raw_combined.T
        total_counts = float(np.sum(raw_combined, dtype=np.float64))
        self._frame_data = frame
        self._frame_total_counts = total_counts

        # If auto-fit is active, update displayed ROI box to current frame's fitted position
        if self._auto_fit_active and self._per_frame_rois is not None and frame_idx < len(self._per_frame_rois):
            cur_roi = self._per_frame_rois[frame_idx]
            rx0, rx1, ry0, ry1 = cur_roi
            pos_x = min(rx0, rx1)
            pos_y = min(ry0, ry1)
            size_x = max(1.0, abs(rx1 - rx0))
            size_y = max(1.0, abs(ry1 - ry0))
            if self._roi_rect_item is not None:
                self._updating_roi_internally = True
                self._roi_rect_item.setPos([pos_x, pos_y])
                self._roi_rect_item.setSize([size_x, size_y])
                self._updating_roi_internally = False
            self._sync_spinboxes_from_bounds(pos_x, pos_x + size_x, pos_y, pos_y + size_y)

        # Update metadata banner (bounds-checked against variable array lengths)
        th_var = self.scan_data.variables.get("th")
        tth_var = self.scan_data.variables.get("tth")
        f1_var = self.scan_data.variables.get("Flipper1")
        th_val = float(th_var.data[frame_idx]) if (th_var is not None and frame_idx < len(th_var.data)) else 0.0
        tth_val = float(tth_var.data[frame_idx]) if (tth_var is not None and frame_idx < len(tth_var.data)) else 0.0
        flip_val = float(f1_var.data[frame_idx]) if (f1_var is not None and frame_idx < len(f1_var.data)) else np.nan
        pol_mode = detect_scan_polarization_mode(self.scan_data)
        is_4ch = pol_mode == "4ch"

        if partner_idx is not None:
            sum_lbl = "uu+dd (NSF sum)" if is_4ch else "u+d (sum)"
            self._set_frame_info(
                f"Frames {frame_idx}+{partner_idx}   θ {th_val:.4f}°   2θ {tth_val:.4f}°   {sum_lbl}   {total_counts:,.0f} counts",
                tone="muted",
            )
        else:
            if pol_mode == "nr":
                spin_str = "NR (unpolarized)"
            elif is_4ch:
                f2_var = self.scan_data.variables.get("Flipper2")
                f2_val = float(f2_var.data[frame_idx]) if (f2_var is not None and frame_idx < len(f2_var.data)) else np.nan
                key_4ch = (
                    (int(round(float(flip_val))), int(round(float(f2_val))))
                    if np.isfinite(flip_val) and np.isfinite(f2_val)
                    else None
                )
                spin_str = {
                    (1, 1): "uu (OFF/OFF)",
                    (1, 0): "ud (OFF/ON)",
                    (0, 0): "dd (ON/ON)",
                    (0, 1): "du (ON/OFF)",
                }.get(key_4ch, "spin ?")
            else:
                spin_str = {0: "d (ON)", 1: "u (OFF)"}.get(flip_val, "spin ?")
            self._set_frame_info(
                f"Frame {frame_idx}   θ {th_val:.4f}°   2θ {tth_val:.4f}°   {spin_str}   {total_counts:,.0f} counts",
                tone="muted",
            )

        self._render_current_frame(raw_combined=raw_combined, total_counts=total_counts)

    def get_session_state(self) -> dict[str, Any]:
        """Serialize DetectorView display settings to a JSON-safe dictionary."""
        locked_levels: list[float] | None = None
        if self.chk_lock_levels.isChecked() and self._has_valid_levels:
            lv = self.colorbar.levels()
            if lv is not None and len(lv) == 2 and np.all(np.isfinite(lv)) and float(lv[1]) > float(lv[0]):
                locked_levels = [float(lv[0]), float(lv[1])]
        return {
            "colormap": str(self.combo_cmap.currentText()),
            "log_scale": bool(self.chk_log_img.isChecked()),
            "show_roi": bool(self.chk_show_roi.isChecked()),
            "spin_filter": str(self.combo_spin_filter.currentData() or "all"),
            "lock_levels": bool(self.chk_lock_levels.isChecked()),
            "locked_levels": locked_levels,
            "x_cut_log_y": bool(self.chk_x_cut_log.isChecked()),
            "y_cut_log_y": bool(self.chk_y_cut_log.isChecked()),
        }

    def apply_session_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore DetectorView display settings from a saved session dictionary."""
        if not isinstance(state, Mapping):
            return
        cmap = state.get("colormap")
        if isinstance(cmap, str):
            idx = self.combo_cmap.findText(cmap)
            if idx >= 0:
                self.combo_cmap.setCurrentIndex(idx)
        if "log_scale" in state:
            self.chk_log_img.setChecked(bool(state["log_scale"]))
        if "show_roi" in state:
            self.chk_show_roi.setChecked(bool(state["show_roi"]))
        if "x_cut_log_y" in state:
            self.chk_x_cut_log.setChecked(bool(state["x_cut_log_y"]))
        if "y_cut_log_y" in state:
            self.chk_y_cut_log.setChecked(bool(state["y_cut_log_y"]))

        spin_val = state.get("spin_filter")
        if isinstance(spin_val, str):
            idx = self.combo_spin_filter.findData(spin_val)
            if idx < 0:
                alt = {"up": "uu", "uu": "up", "down": "dd", "dd": "down"}.get(spin_val)
                if alt is not None:
                    idx = self.combo_spin_filter.findData(alt)
            if idx >= 0:
                self.combo_spin_filter.setCurrentIndex(idx)

        lock_on = bool(state.get("lock_levels", False))
        locked_lv = state.get("locked_levels")
        self.chk_lock_levels.blockSignals(True)
        self.chk_lock_levels.setChecked(lock_on)
        self.chk_lock_levels.blockSignals(False)
        if (
            lock_on
            and isinstance(locked_lv, (list, tuple))
            and len(locked_lv) == 2
            and all(isinstance(v, (int, float)) and np.isfinite(v) for v in locked_lv)
            and float(locked_lv[1]) > float(locked_lv[0])
        ):
            lo, hi = float(locked_lv[0]), float(locked_lv[1])
            self.colorbar.setLevels((lo, hi))
            self.img_item.setLevels((lo, hi))
            self._levels_log_mode = self.chk_log_img.isChecked()
            self._has_valid_levels = True
        self._refresh_current_frame()
