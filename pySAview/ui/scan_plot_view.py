"""Interactive X-Y scan plotter with spin state separation, log scaling, and normalization."""

from __future__ import annotations

import hashlib
import html
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from pySAview.core.colormaps import colormaps
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtCore import QEvent, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pySAview.ui.colormap_range import ColormapRange
from pySAview.core.curve_colors import (
    DATASET_SYMBOLS,
    DEFAULT_SHADE_RANGE,
    DEFAULT_SPIN_FAMILY_SYMBOLS,
    SYMBOL_CHOICES,
    resolve_curve_symbol,
    spin_palette,
)
from pySAview.core.waterfall import waterfall_order, display_values
from pySAview.core.export_tables import (
    reflectivity_table,
    write_pysared_dat,
    write_pysared_summary,
    write_table,
)
from pySAview.core.models import ScanData
from pySAview.core.reduction.background import default_bkg_x_bounds, resolve_bkg_roi, roi_area_ratio
from pySAview.core.reduction.curvature import apply_curvature_by_spin
from pySAview.core.reduction.overillumination import extract_slit_widths
from pySAview.core.reduction.plateau import estimate_multi_curve_plateau_scale
from pySAview.core.reduction.polarization import (
    detect_scan_polarization_mode,
    has_four_channel_flippers,
    has_two_channel_flipper,
    select_reduced_channels,
    spin_style_family,
    split_indices_by_flipper,
)
from pySAview.core.reduction.pysared import ReductionParams, reduce_counts_pysared, trim_curve_mask
from pySAview.core.reduction.roi_extraction import pixel_bounds
from pySAview.core.scan_calculations import (
    PlottedCurve,
    compute_q,
    split_by_flipper,
)
from pySAview.core.normalization import (
    is_count_channel, log_error_bounds,
)
from pySAview.ui import icons
from pySAview.ui.flow_layout import (
    FlowContainer,
    configure_compact_combo,
    fit_combo_popup,
    refresh_combo_popups,
)
from pySAview.ui.plot_tools import (
    ScientificAxisItem, TABLE_FILTERS, ask_output_path, export_plot_image, install_context_export, tool_button,
)
from pySAview.ui.theme import apply_plot_theme, semantic_colors, set_semantic_role
from pySAview.ui.wheel_guard import install_wheel_focus_guard


OVERFLOW_NOTE = ("Offset exceeds display range; reduce spacing. Overflowing points are hidden; "
                 "original data are retained.")


class ScanPlotView(QWidget):
    """Interactive Charting and Analysis View for scanned scan variables."""

    curvature_changed = pyqtSignal(str)
    background_toggled = pyqtSignal(str)
    reduction_params_changed = pyqtSignal(str)
    jump_to_detector_requested = pyqtSignal()
    jump_to_offspec_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.loaded_scans: dict[str, ScanData] = {}
        self.scan_data: ScanData | None = None
        self.reader_provider = lambda _path: None  # wired by MainWindow for read-only lazy BKG/curvature reads
        self.is_dark_mode: bool = False
        self._current_curves: list[PlottedCurve] = []
        self._overlay_keys: list[str] = []
        self._has_explicit_overlay_keys: bool = False
        self._syncing_reduction_ui: bool = False
        self._last_synced_scan_path: str | None = None
        self._plateau_info_role: str = "muted"
        self._red_feedback_role: str = "muted"
        self._plot_dirty: bool = False
        self._data_table_dirty: bool = False
        self._last_table_digest: bytes | None = None
        self._pending_table_state: tuple[list[PlottedCurve], str, str, bytes] | None = None
        self._last_axis_font_key: tuple[float, bool] | None = None

        # Compatibility list widget and buttons kept for test backwards-compatibility
        self.list_datasets = QListWidget()
        self.list_datasets.itemChanged.connect(self._on_dataset_item_changed)
        self.btn_select_all = QPushButton("Select All")
        self.btn_select_all.clicked.connect(self._select_all_datasets)
        self.btn_select_none = QPushButton("Clear")
        self.btn_select_none.clicked.connect(self._select_none_datasets)

        self._init_ui()

    @staticmethod
    def _form_row(form: QFormLayout, label_text: str, widget: QWidget) -> QLabel:
        lbl = QLabel(label_text)
        lbl.setBuddy(widget)
        form.addRow(lbl, widget)
        return lbl

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(True)
        splitter.setMinimumSize(0, 0)
        splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(splitter)

        # ---------------- Left Panel: Controls ----------------
        ctrl_box = QWidget()
        ctrl_box.setMinimumSize(0, 0)
        ctrl_layout = QVBoxLayout(ctrl_box)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)
        ctrl_layout.setSpacing(10)

        self.control_tabs = QTabWidget()
        self.control_tabs.setMinimumSize(0, 0)
        self.control_tabs.setUsesScrollButtons(True)
        self.control_tabs.tabBar().setExpanding(False)
        ctrl_layout.addWidget(self.control_tabs)
        processing_panel = QWidget()
        processing_layout = QVBoxLayout(processing_panel)
        processing_layout.setContentsMargins(4, 4, 4, 4)
        self.control_tabs.addTab(processing_panel, "Data & Processing")

        # 1. Axis Selection Group
        grp_axis = QGroupBox("Scan Variables (Axes)")
        axis_layout = QVBoxLayout(grp_axis)
        axis_layout.setSpacing(6)

        lbl_x = QLabel("X Axis:")
        self.combo_x = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_x.setAccessibleName("X axis variable")
        self.combo_x.setToolTip("Select the horizontal axis variable (e.g. incident angle θ or momentum transfer Q).")
        lbl_x.setBuddy(self.combo_x)
        self.combo_x.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        axis_layout.addWidget(lbl_x)
        axis_layout.addWidget(self.combo_x)

        # Wavelength configuration for Q
        self.row_wavelength = QHBoxLayout()
        self.lbl_wavelength = QLabel("λ (Å):")
        self.spin_wavelength = QDoubleSpinBox()
        self.spin_wavelength.setRange(0.1, 50.0)
        self.spin_wavelength.setValue(5.21)  # Default for SuperADAM monochromatic beam
        self.spin_wavelength.setSingleStep(0.01)
        self.spin_wavelength.setDecimals(3)
        self.spin_wavelength.setAccessibleName("Neutron wavelength in Angstroms")
        self.spin_wavelength.setToolTip(
            "Neutron wavelength λ (Å) used to convert θ to momentum transfer Qz and compute instrumental resolution."
        )
        self.lbl_wavelength.setBuddy(self.spin_wavelength)
        self.spin_wavelength.valueChanged.connect(self._on_wavelength_changed)
        self.row_wavelength.addWidget(self.lbl_wavelength)
        self.row_wavelength.addWidget(self.spin_wavelength)
        axis_layout.addLayout(self.row_wavelength)

        lbl_y = QLabel("Y Axis:")
        self.combo_y = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_y.setAccessibleName("Y axis variable")
        self.combo_y.setToolTip("Select the vertical axis variable (e.g. ROI_Counts or Reflectivity).")
        lbl_y.setBuddy(self.combo_y)
        self.combo_y.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        axis_layout.addWidget(lbl_y)
        axis_layout.addWidget(self.combo_y)

        processing_layout.addWidget(grp_axis)

        # 2. Normalization & Spin Splitting
        grp_processing = QGroupBox("Processing & Polarization")
        proc_layout = QVBoxLayout(grp_processing)
        proc_layout.setSpacing(6)

        lbl_norm = QLabel("Normalization:")
        self.combo_norm = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_norm.setAccessibleName("Normalization mode")
        self.combo_norm.setToolTip(
            "Normalize counts as raw detector counts, ratio to Monitor1, counts per second, or monitor-normalized cps."
        )
        self.combo_norm.addItem("Raw Counts (counts)", "raw")
        self.combo_norm.addItem("Counts / Monitor1 (unscaled ratio)", "monitor")
        self.combo_norm.addItem("Normalized to Time (cps)", "time")
        self.combo_norm.addItem("Monitor norm. cps", "monitor_cps")
        self.combo_norm.setItemData(
            self.combo_norm.count() - 1,
            "Counts / Monitor1 × a fixed reference monitor rate (monitor counts/s): counts per second "
            "at that monitor rate. Set the rate below.", Qt.ItemDataRole.ToolTipRole)
        fit_combo_popup(self.combo_norm)
        lbl_norm.setBuddy(self.combo_norm)
        self.combo_norm.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        proc_layout.addWidget(lbl_norm)
        proc_layout.addWidget(self.combo_norm)

        self.lbl_reference_rate = QLabel("Reference monitor rate (monitor counts/s):")
        self.lbl_reference_rate.setWordWrap(True)
        self.spin_reference_rate = QDoubleSpinBox()
        self.spin_reference_rate.setRange(0.000001, 1e12)
        self.spin_reference_rate.setDecimals(6)
        self.spin_reference_rate.setValue(1.0)
        self.spin_reference_rate.setAccessibleName("Reference monitor rate")
        self.spin_reference_rate.valueChanged.connect(self._on_axis_or_setting_changed)
        self.spin_reference_rate.setToolTip("Fixed exact display scale shared by every overlaid scan; not estimated from each scan.")
        self.lbl_reference_rate.setBuddy(self.spin_reference_rate)
        proc_layout.addWidget(self.lbl_reference_rate)
        proc_layout.addWidget(self.spin_reference_rate)
        self.lbl_reference_rate.hide()
        self.spin_reference_rate.hide()

        uncertainty_tip = (
            "Fixed pySAred 1.5.3 convention: dI = 1 at I = 0, sqrt(I) for I > 0, sqrt(I + k²·I_bkg) after BKG "
            "subtraction, propagated through monitor/time, overillumination, and scale factor. Supplied variances "
            "use first-order propagation."
        )
        lbl_unc_hdr = QLabel("Counting uncertainty:")
        self.lbl_uncertainty_info = QLabel("pySAred 1.5.3 (1σ propagated)")
        self.lbl_uncertainty_info.setWordWrap(True)
        self.lbl_uncertainty_info.setMinimumWidth(0)
        self.lbl_uncertainty_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_uncertainty_info.setToolTip(uncertainty_tip)
        self.lbl_uncertainty_info.setAccessibleName("Counting uncertainty method: pySAred 1.5.3 1-sigma propagated")
        set_semantic_role(self.lbl_uncertainty_info, "muted", is_dark=self.is_dark_mode)
        # Keep hidden single-item combo_uncertainty for preferences/API backwards compatibility
        self.combo_uncertainty = configure_compact_combo(QComboBox(self), min_chars=10)
        self.combo_uncertainty.addItem("pySAred 1.5.3 (1σ propagated)", "pysared")
        self.combo_uncertainty.setToolTip(uncertainty_tip)
        self.combo_uncertainty.setAccessibleName("Counting uncertainty convention (fixed pySAred 1.5.3)")
        self.combo_uncertainty.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        self.combo_uncertainty.hide()
        proc_layout.addWidget(lbl_unc_hdr)
        proc_layout.addWidget(self.lbl_uncertainty_info)
        sigma_row = QFormLayout()
        self.combo_sigma = QComboBox()
        for level in range(1, 7):
            self.combo_sigma.addItem(f"{level}σ", level)
        self.combo_sigma.setCurrentIndex(0)  # 1σ default matching pySAred 1.5.3
        self.combo_sigma.setAccessibleName("Error bar sigma multiplier")
        self.combo_sigma.setToolTip(
            "Display width for error bars (± selected multiple of 1σ standard uncertainty). "
            "Exported standard uncertainty and pySAred .dat dI always stay at 1σ."
        )
        self.combo_sigma.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        self._form_row(sigma_row, "Sigma:", self.combo_sigma)
        proc_layout.addLayout(sigma_row)

        lbl_spin = QLabel("Polarization (Spin State):")
        self.combo_spin = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_spin.setAccessibleName("Polarization spin state filter")
        self.combo_spin.setToolTip(
            "Split curves by spin state (u/d or uu/ud/dd/du), combine all points, or show specific polarization channels."
        )
        self.combo_spin.addItem("Split by Spin State (d/u, uu/ud/dd/du, or NR)", "split")
        self.combo_spin.addItem("Combined / Unpolarized (NR)", "all")
        self.combo_spin.addItem("d / dd — Down only (Flipper ON / 0)", "flipper0")
        self.combo_spin.addItem("u / uu — Up only (Flipper OFF / 1)", "flipper1")
        self.combo_spin.addItem("ud — Spin-Flip (Up → Down)", "ud")
        self.combo_spin.addItem("du — Spin-Flip (Down → Up)", "du")
        self.combo_spin.addItem("NSF only (uu / dd)", "nsf")
        self.combo_spin.addItem("SF only (ud / du)", "sf")
        fit_combo_popup(self.combo_spin)
        lbl_spin.setBuddy(self.combo_spin)
        self.combo_spin.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        proc_layout.addWidget(lbl_spin)
        proc_layout.addWidget(self.combo_spin)

        processing_layout.addWidget(grp_processing)
        processing_layout.addStretch()

        # 2b. Per-Scan Data Reduction Tab (Option A — pySAred 1.5.3)
        self.control_tabs.addTab(self._build_reduction_tab(), "Reduction")

        # 3. Plot Display Options
        grp_display = QGroupBox("Chart Display Options")
        disp_layout = QVBoxLayout(grp_display)
        disp_layout.setSpacing(6)

        symbol_mode_form = QFormLayout()
        self.combo_symbol_mode = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_symbol_mode.addItem("Spin state (u/d/ud/du)", "spin")
        self.combo_symbol_mode.addItem("Scan (each loaded file)", "scan")
        fit_combo_popup(self.combo_symbol_mode)
        self.combo_symbol_mode.setAccessibleName("Vary marker symbols by spin state or scan")
        self.combo_symbol_mode.setToolTip(
            "Choose whether marker shapes distinguish spin states (u/d/ud/du) or each loaded scan file."
        )
        self.combo_symbol_mode.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        self._form_row(symbol_mode_form, "Vary symbols by:", self.combo_symbol_mode)
        disp_layout.addLayout(symbol_mode_form)

        # Compact channel-style visibility filter: Auto (matches plotted curves) | NR | 2 | 4 | All
        channel_filter_row = QHBoxLayout()
        channel_filter_row.setContentsMargins(0, 0, 0, 0)
        channel_filter_row.setSpacing(4)
        lbl_style_channels = QLabel("Channels:")
        lbl_style_channels.setToolTip(
            "Filter which channel colormap/style boxes are shown (display-only; does not filter plotted data)."
        )
        channel_filter_row.addWidget(lbl_style_channels)
        self._spin_style_filter_mode: str = "auto"
        self.spin_style_filter_group = QButtonGroup(self)
        self.spin_style_filter_group.setExclusive(True)
        self.spin_style_filter_buttons: dict[str, QPushButton] = {}
        btn_strip = QHBoxLayout()
        btn_strip.setContentsMargins(0, 0, 0, 0)
        btn_strip.setSpacing(3)
        for mode_key, text, a11y_name, tip in (
            ("auto", "Auto", "Auto-show active channel styles",
             "Show only the colormap and style controls used by the currently plotted curves."),
            ("nr", "NR", "Show NR unpolarized style",
             "Show only the Unpolarized / Combined (NR) style controls."),
            ("2ch", "2", "Show 2-channel PNR styles",
             "Show 2-channel PNR (d and u) style controls."),
            ("4ch", "4", "Show 4-channel PNR styles",
             "Show 4-channel PNR (d/dd, u/uu, ud, and du) style controls."),
            ("all", "All", "Show all channel styles",
             "Show all five channel style groups (NR, d, u, ud, and du)."),
        ):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setChecked(mode_key == "auto")
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setAccessibleName(a11y_name)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, mk=mode_key: self.set_spin_style_filter(mk))
            self.spin_style_filter_group.addButton(btn)
            self.spin_style_filter_buttons[mode_key] = btn
            btn_strip.addWidget(btn)
        channel_filter_row.addLayout(btn_strip, 1)
        disp_layout.addLayout(channel_filter_row)
        self._apply_channel_filter_styles()

        self.shade_range = DEFAULT_SHADE_RANGE
        self.spin_style_controls: dict[str, dict[str, Any]] = {}
        self.spin_style_groups: dict[str, QGroupBox] = {}
        for spin, title, default_map, desc in (
            ("nr", "NR — Unpolarized / Combined", "viridis", "Unpolarized (NR / Combined)"),
            ("d", "d / dd — Down (Flipper ON / 0)", "Blues", "Spin down (d/dd)"),
            ("u", "u / uu — Up (Flipper OFF / 1)", "Reds", "Spin up (u/uu)"),
            ("ud", "ud — Spin-Flip (↑↓)", "Greens", "Spin-flip ud"),
            ("du", "du — Spin-Flip (↓↑)", "Purples", "Spin-flip du"),
        ):
            group = QGroupBox(title)
            form = QFormLayout(group)
            palette = configure_compact_combo(QComboBox(), min_chars=8)
            palette.addItems(sorted(colormaps, key=str.casefold))
            palette.setCurrentText(default_map)
            fit_combo_popup(palette)
            palette.setAccessibleName(f"{desc} colormap")
            palette.setToolTip("Matplotlib colormap for this spin family; loaded files use different shades.")
            preview = ColormapRange()
            preview.setColormap(default_map)
            preview.setRange(*self.shade_range)
            preview.setTheme(self.is_dark_mode)
            preview.setAccessibleName(f"{desc} colormap shade range")
            preview.rangeChanged.connect(self._on_shade_range_changed)
            self._form_row(form, "Colormap:", palette)
            self._form_row(form, "Shades:", preview)

            symbol_combo = configure_compact_combo(QComboBox(), min_chars=8)
            for sym_label, sym_code in SYMBOL_CHOICES:
                symbol_combo.addItem(sym_label, sym_code)
            default_sym = DEFAULT_SPIN_FAMILY_SYMBOLS[spin]
            sym_idx = symbol_combo.findData(default_sym)
            if sym_idx >= 0:
                symbol_combo.setCurrentIndex(sym_idx)
            fit_combo_popup(symbol_combo)
            symbol_combo.setAccessibleName(f"{desc} marker symbol")
            symbol_combo.setToolTip(
                "Marker symbol for this spin family when 'Vary symbols by' is set to Spin state."
            )
            self._form_row(form, "Symbol:", symbol_combo)

            line_style = QComboBox()
            line_style.addItem("Solid", "solid")
            line_style.addItem("Dashed", "dashed")
            line_style.setAccessibleName(f"{desc} line style")
            line_style.setToolTip("Draw connecting lines solid or dashed for this spin family.")
            self._form_row(form, "Line style:", line_style)

            line_width = QDoubleSpinBox()
            line_width.setRange(0.5, 12)
            line_width.setDecimals(1)
            line_width.setSingleStep(0.5)
            line_width.setValue(2)
            line_width.setSuffix(" px")
            line_width.setAccessibleName(f"{desc} line width")
            line_width.setToolTip("Curve and error-bar stroke width in pixels for this spin family.")
            self._form_row(form, "Line width:", line_width)

            marker_size = QDoubleSpinBox()
            marker_size.setRange(0, 24)
            marker_size.setDecimals(1)
            marker_size.setValue(5)
            marker_size.setSuffix(" px")
            marker_size.setAccessibleName(f"{desc} marker size")
            marker_size.setToolTip("Zero hides markers for this spin channel.")
            self._form_row(form, "Marker size:", marker_size)

            self.spin_style_controls[spin] = {
                "colormap": palette,
                "preview": preview,
                "symbol": symbol_combo,
                "line_style": line_style,
                "line_width": line_width,
                "marker_size": marker_size,
            }
            self.spin_style_groups[spin] = group
            disp_layout.addWidget(group)
        self.combo_nr_colormap = self.spin_style_controls["nr"]["colormap"]
        self.combo_down_colormap = self.spin_style_controls["d"]["colormap"]
        self.combo_up_colormap = self.spin_style_controls["u"]["colormap"]
        self.combo_ud_colormap = self.spin_style_controls["ud"]["colormap"]
        self.combo_du_colormap = self.spin_style_controls["du"]["colormap"]
        for controls in self.spin_style_controls.values():
            controls["colormap"].currentTextChanged.connect(self._on_axis_or_setting_changed)
            controls["symbol"].currentIndexChanged.connect(self._on_axis_or_setting_changed)
            controls["line_style"].currentIndexChanged.connect(self._on_axis_or_setting_changed)
            controls["line_width"].valueChanged.connect(self._on_axis_or_setting_changed)
            controls["marker_size"].valueChanged.connect(self._on_axis_or_setting_changed)

        scales_row = QHBoxLayout()
        self.chk_log_y = QCheckBox("Log Y")
        self.chk_log_y.setChecked(True)
        self.chk_log_y.setAccessibleName("Logarithmic Y axis")
        self.chk_log_y.setToolTip("Display the vertical axis on a base-10 logarithmic scale (Shortcut: L).")
        self.chk_log_y.toggled.connect(self._on_axis_or_setting_changed)
        scales_row.addWidget(self.chk_log_y)

        self.chk_log_x = QCheckBox("Log X")
        self.chk_log_x.setAccessibleName("Logarithmic X axis")
        self.chk_log_x.setToolTip("Display the horizontal axis on a base-10 logarithmic scale (Shortcut: Shift+L).")
        self.chk_log_x.toggled.connect(self._on_axis_or_setting_changed)
        scales_row.addWidget(self.chk_log_x)
        disp_layout.addLayout(scales_row)

        lbl_style = QLabel("Plot Style:")
        self.combo_style = QComboBox()
        self.combo_style.addItem("Line + Points", "both")
        self.combo_style.addItem("Line Only", "line")
        self.combo_style.addItem("Points Only", "points")
        self.combo_style.setAccessibleName("Plot drawing style")
        self.combo_style.setToolTip("Show connecting lines and markers, lines only, or markers only.")
        lbl_style.setBuddy(self.combo_style)
        self.combo_style.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        disp_layout.addWidget(lbl_style)
        disp_layout.addWidget(self.combo_style)

        self.chk_errors = QCheckBox("Show Intervals / Uncertainties")
        self.chk_errors.setChecked(True)
        self.chk_errors.setAccessibleName("Show uncertainty error bars")
        self.chk_errors.setToolTip("Show or hide uncertainty error bars on plotted curves.")
        self.chk_errors.toggled.connect(self._on_axis_or_setting_changed)
        disp_layout.addWidget(self.chk_errors)
        self.chk_show_legend = QCheckBox("Show legend")
        self.chk_show_legend.setChecked(True)
        self.chk_show_legend.setAccessibleName("Show chart legend")
        self.chk_show_legend.setToolTip("Show or hide the curve legend inside the plot area.")
        self.chk_show_legend.toggled.connect(self._apply_chart_display)
        disp_layout.addWidget(self.chk_show_legend)
        font_row = QFormLayout()
        self.combo_legend_param = configure_compact_combo(QComboBox(), min_chars=12)
        self.combo_legend_param.setAccessibleName("Legend scan parameter")
        self.combo_legend_param.setToolTip(
            "Choose which scan parameter (run number, subtitle, environment sensor, or motor) "
            "labels each curve alongside its spin state in the legend."
        )
        self._populate_default_legend_params()
        self.combo_legend_param.currentIndexChanged.connect(self._on_axis_or_setting_changed)
        self._form_row(font_row, "Legend label:", self.combo_legend_param)

        self.spin_legend_font_size = QDoubleSpinBox()
        self.spin_legend_font_size.setRange(6, 32)
        self.spin_legend_font_size.setDecimals(0)
        self.spin_legend_font_size.setValue(10)
        self.spin_legend_font_size.setSuffix(" pt")
        self.spin_legend_font_size.setAccessibleName("Chart legend font size")
        self.spin_legend_font_size.setToolTip("Font size for curve labels inside the chart legend.")
        self.spin_legend_font_size.valueChanged.connect(self._apply_chart_display)
        self._form_row(font_row, "Legend font size:", self.spin_legend_font_size)

        self.spin_axis_font_size = QDoubleSpinBox()
        self.spin_axis_font_size.setRange(6, 32)
        self.spin_axis_font_size.setDecimals(0)
        self.spin_axis_font_size.setValue(11)
        self.spin_axis_font_size.setSuffix(" pt")
        self.spin_axis_font_size.setAccessibleName("Chart axis font size")
        self.spin_axis_font_size.setToolTip("Font size for axis titles and tick labels.")
        self.spin_axis_font_size.valueChanged.connect(self._apply_chart_display)
        self._form_row(font_row, "Axis font size:", self.spin_axis_font_size)
        disp_layout.addLayout(font_row)

        self.chk_waterfall = QCheckBox("Waterfall: offset scans")
        self.chk_waterfall.setAccessibleName("Waterfall offset scans")
        self.chk_waterfall.setToolTip("Numbered scans ascend from the base; other files follow in load order. Both spins share an offset. Tables and exports are unchanged.")
        disp_layout.addWidget(self.chk_waterfall)
        self.combo_waterfall_mode = QComboBox()
        self.combo_waterfall_mode.addItem("Logarithmic (decades)", "log")
        self.combo_waterfall_mode.addItem("Linear (Y units)", "linear")
        self.combo_waterfall_mode.setAccessibleName("Waterfall offset mode")
        self.combo_waterfall_mode.setToolTip("Multiply scans by powers of 10 (logarithmic) or add a fixed offset (linear).")
        self.spin_waterfall_spacing = QDoubleSpinBox()
        self.spin_waterfall_spacing.setDecimals(3)
        self.spin_waterfall_spacing.setRange(0.001, 1000000)
        self.spin_waterfall_spacing.setValue(1.0)
        self.spin_waterfall_spacing.setAccessibleName("Waterfall spacing per scan")
        self.spin_waterfall_spacing.setToolTip("Vertical separation applied between consecutive overlaid scans.")
        waterfall_form = QFormLayout()
        self._form_row(waterfall_form, "Offset mode:", self.combo_waterfall_mode)
        self._form_row(waterfall_form, "Spacing per scan:", self.spin_waterfall_spacing)
        disp_layout.addLayout(waterfall_form)
        self.combo_waterfall_mode.setEnabled(False)
        self.spin_waterfall_spacing.setEnabled(False)
        self.chk_waterfall.toggled.connect(self._on_waterfall_changed)
        self.combo_waterfall_mode.currentIndexChanged.connect(self._on_waterfall_changed)
        self.spin_waterfall_spacing.valueChanged.connect(self._on_axis_or_setting_changed)

        disp_layout.addStretch()
        self.control_tabs.addTab(grp_display, "Chart Display Options")

        # 4. Action Buttons
        self.btn_reset = QPushButton("Reset View / Auto-Scale")
        self.btn_reset.setIcon(icons.get_icon("maximize", is_dark=self.is_dark_mode))
        self.btn_reset.setAccessibleName("Reset view and auto-scale")
        self.btn_reset.setToolTip("Auto-scale chart axes to fit all visible curves (Shortcut: F).")
        self.btn_reset.clicked.connect(self._reset_zoom)
        ctrl_layout.addWidget(self.btn_reset)

        ctrl_layout.addStretch()
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        controls_scroll.setMinimumSize(0, 0)
        controls_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        controls_scroll.setWidget(ctrl_box)
        splitter.addWidget(controls_scroll)

        # ---------------- Right Panel: Plot & Data Tabs ----------------
        right_box = QWidget()
        right_box.setMinimumSize(0, 0)
        right_box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        right_layout = QVBoxLayout(right_box)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        # Coordinate readout header
        header_row = QHBoxLayout()
        self.lbl_title = QLabel("Load a scan file to plot data.")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_title.setMinimumWidth(0)
        self.lbl_title.setMinimumHeight(0)
        self.lbl_title.setTextFormat(Qt.TextFormat.PlainText)
        set_semantic_role(self.lbl_title, "title", is_dark=self.is_dark_mode)
        header_row.addWidget(self.lbl_title, 1)

        self.lbl_coords = QLabel("Cursor: (X: -- , Y: --)")
        set_semantic_role(self.lbl_coords, "muted", is_dark=self.is_dark_mode)
        self.lbl_coords.setMinimumWidth(0)
        self.lbl_coords.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_coords.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        right_layout.addLayout(header_row)
        # Only warnings/notes are shown; the full processing description is kept in
        # ``processing_status`` (export header, docs/normalization.md).
        self.processing_status = ""
        self.lbl_processing = QLabel("")
        self.lbl_processing.setVisible(False)
        self.lbl_processing.setWordWrap(True)
        self.lbl_processing.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_processing.setMinimumWidth(0)
        self.lbl_processing.setContentsMargins(4, 2, 4, 2)
        self.lbl_processing.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_processing.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        set_semantic_role(self.lbl_processing, "warning", is_dark=self.is_dark_mode)
        right_layout.addWidget(self.lbl_processing)

        # Interactive Plot Toolbar (Pan, Box Zoom, Zoom In, Zoom Out, Auto-scale, Log Toggles)
        toolbar_row = FlowContainer(margin=0, h_spacing=6, v_spacing=4)

        self.btn_pan = tool_button("Pan: drag to move the chart", checkable=True)
        self.btn_pan.setAccessibleName("Pan chart")
        self.btn_pan.setChecked(True)
        self.btn_pan.clicked.connect(self._set_mouse_mode_pan)
        self.btn_box_zoom = tool_button("Box zoom: drag a rectangle to zoom", checkable=True)
        self.btn_box_zoom.setAccessibleName("Box zoom")
        self.btn_box_zoom.clicked.connect(self._set_mouse_mode_box_zoom)
        self.mouse_mode_group = QButtonGroup(self)
        self.mouse_mode_group.addButton(self.btn_pan)
        self.mouse_mode_group.addButton(self.btn_box_zoom)
        self.btn_zoom_in = tool_button("Zoom in")
        self.btn_zoom_in.setAccessibleName("Zoom in")
        self.btn_zoom_in.clicked.connect(self._zoom_in)
        self.btn_zoom_out = tool_button("Zoom out")
        self.btn_zoom_out.setAccessibleName("Zoom out")
        self.btn_zoom_out.clicked.connect(self._zoom_out)
        self.btn_reset_view = tool_button("Fit all curves (Shortcut: F)")
        self.btn_reset_view.setAccessibleName("Fit all curves")
        self.btn_reset_view.clicked.connect(self._reset_zoom)
        self.btn_tool_log_y = self._make_log_tool_button("Log Y", "Log Y: logarithmic / linear Y axis (Shortcut: L)")
        self.btn_tool_log_y.setChecked(self.chk_log_y.isChecked())
        self.btn_tool_log_y.toggled.connect(self._on_tool_log_y_toggled)
        self.btn_tool_log_x = self._make_log_tool_button("Log X", "Log X: logarithmic / linear X axis (Shortcut: Shift+L)")
        self.btn_tool_log_x.setChecked(self.chk_log_x.isChecked())
        self.btn_tool_log_x.toggled.connect(self._on_tool_log_x_toggled)
        self._apply_log_button_styles()
        self.btn_toggle_q = tool_button(
            "X axis: toggle incident angle θ (°) / momentum transfer Q (Å⁻¹) (Shortcut: Q)",
            checkable=True,
        )
        self._set_x_symbol("θ")
        self.btn_toggle_q.clicked.connect(self._toggle_theta_q)
        self.btn_export_plot = tool_button("Export the chart as a PNG or SVG image")
        self.btn_export_plot.setAccessibleName("Export chart image")
        self.btn_export_plot.clicked.connect(self.export_image)
        for btn in (self.btn_pan, self.btn_box_zoom, self.btn_zoom_in, self.btn_zoom_out, self.btn_reset_view):
            toolbar_row.addWidget(btn)
        for btn in (self.btn_tool_log_y, self.btn_tool_log_x, self.btn_toggle_q, self.btn_export_plot):
            toolbar_row.addWidget(btn)
        # The cursor readout shares the toolbar row, as in the other plot tabs.
        toolbar_row.addWidget(self.lbl_coords)
        right_layout.addWidget(toolbar_row)

        # pyqtgraph Plot (consistent 10ⁿ scientific Y-axis ticks across all decades)
        self.plot_widget = pg.PlotWidget(axisItems={"left": ScientificAxisItem(orientation="left")})
        self.plot_widget.setMinimumSize(0, 0)
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        install_context_export(self.plot_widget, self._default_export_name("reflectivity", ".png"), self._source_paths)
        self.legend = self.plot_widget.addLegend()
        self.legend.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-15, 15))
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.plot_widget.getViewBox().setMouseMode(pg.ViewBox.PanMode)
        apply_plot_theme(self.plot_widget, self.is_dark_mode)
        right_layout.addWidget(self.plot_widget, 3)

        # Bottom Panel: Statistics and Spreadsheet
        data_header = QHBoxLayout()
        self.lbl_data_title = QLabel("Plotted Data Points")
        self.lbl_data_title.setMinimumWidth(0)
        self.lbl_data_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_data_title, "section-title", is_dark=self.is_dark_mode)
        data_header.addWidget(self.lbl_data_title, 1)
        self.btn_toggle_data_panel = QPushButton()
        self.btn_toggle_data_panel.setCheckable(True)
        self.btn_toggle_data_panel.setChecked(True)
        self.btn_toggle_data_panel.setFixedSize(28, 26)
        self.btn_toggle_data_panel.setAccessibleName("Collapse or expand curve data panel")
        # Retain the existing preference key for previously saved visibility.
        self.chk_show_data_panel = self.btn_toggle_data_panel
        data_header.addWidget(self.btn_toggle_data_panel)
        right_layout.addLayout(data_header)
        bottom_tabs = self.bottom_tabs = QTabWidget()
        bottom_tabs.setMinimumSize(0, 0)
        bottom_tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        bottom_tabs.setUsesScrollButtons(True)
        bottom_tabs.tabBar().setExpanding(False)
        self.chk_show_data_panel.toggled.connect(self._update_data_panel_toggle)
        self._update_data_panel_toggle()

        # Numerical data table
        tab_data = QWidget()
        data_tbl_layout = QVBoxLayout(tab_data)
        data_tbl_layout.setContentsMargins(4, 4, 4, 4)
        self._curve_data_table = QTableWidget()
        self._curve_data_table.setMinimumSize(0, 0)
        self._curve_data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._curve_data_table.setAlternatingRowColors(True)
        self._curve_data_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._curve_data_table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._curve_data_table.setAccessibleName("Plotted data points table")
        data_tbl_layout.addWidget(self._curve_data_table)
        bottom_tabs.addTab(tab_data, "Plotted Data Points")

        right_layout.addWidget(bottom_tabs, 1)

        splitter.addWidget(right_box)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([320, 760])
        install_wheel_focus_guard(self)
        self._install_view_shortcuts()

    def _install_view_shortcuts(self) -> None:
        """Install view-scoped keyboard shortcuts guarded against text/combo/spinbox focus."""
        for w in self.findChildren(QWidget):
            if isinstance(w, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit)):
                w.installEventFilter(self)

        self._shortcut_log_y = QShortcut(QKeySequence("L"), self)
        self._shortcut_log_y.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_log_y.activated.connect(lambda: self._run_view_shortcut(self.chk_log_y.toggle))

        self._shortcut_log_x = QShortcut(QKeySequence("Shift+L"), self)
        self._shortcut_log_x.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_log_x.activated.connect(lambda: self._run_view_shortcut(self.chk_log_x.toggle))

        self._shortcut_toggle_q = QShortcut(QKeySequence("Q"), self)
        self._shortcut_toggle_q.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_toggle_q.activated.connect(lambda: self._run_view_shortcut(self._toggle_theta_q))

        self._shortcut_fit = QShortcut(QKeySequence("F"), self)
        self._shortcut_fit.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_fit.activated.connect(lambda: self._run_view_shortcut(self._reset_zoom))

    @staticmethod
    def _is_text_input_widget(widget: QWidget | None) -> bool:
        if widget is None:
            return False
        if isinstance(widget, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit)):
            return True
        parent = widget.parentWidget()
        return isinstance(parent, (QAbstractSpinBox, QComboBox))

    def _run_view_shortcut(self, callback) -> None:
        if self._is_text_input_widget(QApplication.focusWidget()):
            return
        callback()

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and self._is_text_input_widget(obj):
            if event.key() in (Qt.Key.Key_L, Qt.Key.Key_Q, Qt.Key.Key_F):
                mods = event.modifiers() & ~Qt.KeyboardModifier.ShiftModifier
                if mods == Qt.KeyboardModifier.NoModifier:
                    event.accept()
                    return True
        return super().eventFilter(obj, event)

    def _on_wavelength_changed(self, value: float) -> None:
        if hasattr(self, "spin_red_wavelength") and abs(self.spin_red_wavelength.value() - value) > 1e-9:
            with QSignalBlocker(self.spin_red_wavelength):
                self.spin_red_wavelength.setValue(value)
        self._on_axis_or_setting_changed()

    def _on_red_wavelength_changed(self, value: float) -> None:
        if abs(self.spin_wavelength.value() - value) > 1e-9:
            with QSignalBlocker(self.spin_wavelength):
                self.spin_wavelength.setValue(value)
        self._on_axis_or_setting_changed()

    def _set_plateau_feedback(self, text: str, role: str) -> None:
        self._plateau_info_role = role
        set_semantic_role(self.lbl_plateau_info, role, is_dark=self.is_dark_mode)
        self.lbl_plateau_info.setText(text)
        self.lbl_plateau_info.setVisible(bool(text))

    def _set_reduction_feedback(self, text: str, role: str) -> None:
        self._red_feedback_role = role
        set_semantic_role(self.lbl_red_feedback, role, is_dark=self.is_dark_mode)
        self.lbl_red_feedback.setText(text)
        self.lbl_red_feedback.setVisible(bool(text))

    # --------------------------------------------------------- Reduction Tab (pySAred 1.5.3)
    def _build_reduction_tab(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumSize(0, 0)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Scope banner: strictly per active scan
        grp_scope = QGroupBox("Active Scan (per-scan reduction)")
        grp_scope.setMinimumSize(0, 0)
        scope_layout = QVBoxLayout(grp_scope)
        scope_layout.setSpacing(5)
        self.lbl_red_scan = QLabel("No active scan")
        self.lbl_red_scan.setWordWrap(True)
        self.lbl_red_scan.setMinimumWidth(0)
        self.lbl_red_scan.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_red_scan, "accent", is_dark=self.is_dark_mode)
        scope_layout.addWidget(self.lbl_red_scan)
        self.lbl_red_slits = QLabel("Slits: --")
        self.lbl_red_slits.setWordWrap(True)
        self.lbl_red_slits.setMinimumWidth(0)
        self.lbl_red_slits.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_red_slits, "muted", is_dark=self.is_dark_mode)
        scope_layout.addWidget(self.lbl_red_slits)
        self.btn_copy_reduction = QPushButton("Copy Settings to Checked Scans")
        self.btn_copy_reduction.setAccessibleName("Copy reduction settings to checked scans")
        self.btn_copy_reduction.setToolTip(
            "Explicitly clone the active scan's reduction parameters onto every other checked raw scan "
            "(pre-reduced scans are skipped; settings are never auto-inherited)."
        )
        self.btn_copy_reduction.clicked.connect(self._copy_reduction_to_checked)
        scope_layout.addWidget(self.btn_copy_reduction)
        self.btn_reset_reduction = QPushButton("Reset Reduction Settings")
        self.btn_reset_reduction.setAccessibleName("Reset reduction settings for active scan")
        self.btn_reset_reduction.setToolTip(
            "Reset the active scan's reduction parameters back to defaults (preserves Signal ROI and source files)."
        )
        self.btn_reset_reduction.clicked.connect(self._reset_active_reduction)
        scope_layout.addWidget(self.btn_reset_reduction)
        self.lbl_red_feedback = QLabel("")
        self.lbl_red_feedback.setWordWrap(True)
        self.lbl_red_feedback.setMinimumWidth(0)
        self.lbl_red_feedback.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_red_feedback, "muted", is_dark=self.is_dark_mode)
        self.lbl_red_feedback.setVisible(False)
        scope_layout.addWidget(self.lbl_red_feedback)
        layout.addWidget(grp_scope)

        # 1. Overillumination (Footprint)
        grp_ovl = QGroupBox("Overillumination (Footprint)")
        grp_ovl.setMinimumSize(0, 0)
        ovl_layout = QVBoxLayout(grp_ovl)
        ovl_layout.setSpacing(5)
        self.chk_overillumination = QCheckBox("Apply overillumination correction")
        self.chk_overillumination.setAccessibleName("Apply overillumination correction")
        self.chk_overillumination.setToolTip("Divide intensity and uncertainty by trapezoidal beam footprint factor c₀ (pySAred 1.5.3).")
        ovl_layout.addWidget(self.chk_overillumination)
        ovl_form = QFormLayout()
        self.spin_sample_length = QDoubleSpinBox()
        self.spin_sample_length.setRange(0.1, 500.0)
        self.spin_sample_length.setDecimals(2)
        self.spin_sample_length.setSingleStep(1.0)
        self.spin_sample_length.setValue(50.0)
        self.spin_sample_length.setSuffix(" mm")
        self.spin_sample_length.setKeyboardTracking(False)
        self.spin_sample_length.setAccessibleName("Sample length in millimeters")
        self.spin_sample_length.setToolTip(
            "Physical sample length along the beam (mm) used to compute the trapezoidal footprint factor c₀."
        )
        self._form_row(ovl_form, "Sample length:", self.spin_sample_length)
        ovl_layout.addLayout(ovl_form)
        self.chk_show_overill_curve = QCheckBox("Show footprint factor c₀ on chart")
        self.chk_show_overill_curve.setAccessibleName("Show footprint factor c0 on chart")
        self.chk_show_overill_curve.setToolTip("Overlay the calculated footprint factor c₀ (0..1) on the chart.")
        ovl_layout.addWidget(self.chk_show_overill_curve)
        layout.addWidget(grp_ovl)

        # 2. Skip Points & Trimming (directly below overillumination for transmitted-beam overlap)
        grp_trim = QGroupBox("Skip Points & Trimming")
        grp_trim.setMinimumSize(0, 0)
        trim_layout = QVBoxLayout(grp_trim)
        trim_layout.setSpacing(5)
        trim_form = QFormLayout()
        self.spin_skip_left = QSpinBox()
        self.spin_skip_left.setRange(0, 10000)
        self.spin_skip_left.setKeyboardTracking(False)
        self.spin_skip_left.setAccessibleName("Skip first points")
        self.spin_skip_left.setToolTip("Exclude this many low-angle points from the start of each spin curve.")
        self._form_row(trim_form, "Skip first pts:", self.spin_skip_left)

        self.spin_skip_right = QSpinBox()
        self.spin_skip_right.setRange(0, 10000)
        self.spin_skip_right.setKeyboardTracking(False)
        self.spin_skip_right.setAccessibleName("Skip last points")
        self.spin_skip_right.setToolTip("Exclude this many high-angle points from the end of each spin curve.")
        self._form_row(trim_form, "Skip last pts:", self.spin_skip_right)
        trim_layout.addLayout(trim_form)

        self.chk_remove_zeros = QCheckBox("Remove zero-intensity points")
        self.chk_remove_zeros.setAccessibleName("Remove zero-intensity points")
        self.chk_remove_zeros.setToolTip("Exclude points with zero or negative reduced intensity from plots and .dat exports.")
        trim_layout.addWidget(self.chk_remove_zeros)
        layout.addWidget(grp_trim)

        # 3. Scale Factor
        grp_scale = QGroupBox("Scale Factor")
        grp_scale.setMinimumSize(0, 0)
        scale_layout = QVBoxLayout(grp_scale)
        scale_layout.setSpacing(5)
        self.chk_scale_factor = QCheckBox("Divide intensity by scale factor")
        self.chk_scale_factor.setAccessibleName("Divide intensity by scale factor")
        self.chk_scale_factor.setToolTip(
            "Divide intensity by a manual constant, or estimate R = 1 from the total-reflection plateau."
        )
        scale_layout.addWidget(self.chk_scale_factor)
        scale_form = QFormLayout()
        self.spin_scale_factor = QDoubleSpinBox()
        self.spin_scale_factor.setRange(1e-12, 1e12)
        self.spin_scale_factor.setDecimals(9)
        self.spin_scale_factor.setSingleStep(1.0)
        self.spin_scale_factor.setValue(1.0)
        self.spin_scale_factor.setKeyboardTracking(False)
        self.spin_scale_factor.setEnabled(False)
        self.spin_scale_factor.setAccessibleName("Manual scale factor")
        self.spin_scale_factor.setToolTip("Positive divisor applied to both intensity and uncertainty when scaling is enabled.")
        self._form_row(scale_form, "Scale factor:", self.spin_scale_factor)
        scale_layout.addLayout(scale_form)
        self.btn_auto_scale = QPushButton("Auto (Plateau → 1)")
        self.btn_auto_scale.setAccessibleName("Auto estimate plateau scale factor")
        self.btn_auto_scale.setToolTip(
            "Estimate the pre-critical-edge total-reflection plateau (R = 1) after active "
            "background, curvature, normalization, and overillumination corrections."
        )
        self.btn_auto_scale.clicked.connect(self._on_auto_plateau_scale)
        scale_layout.addWidget(self.btn_auto_scale)
        self.lbl_plateau_info = QLabel("")
        self.lbl_plateau_info.setWordWrap(True)
        self.lbl_plateau_info.setMinimumWidth(0)
        self.lbl_plateau_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_plateau_info, "muted", is_dark=self.is_dark_mode)
        self.lbl_plateau_info.setVisible(False)
        scale_layout.addWidget(self.lbl_plateau_info)
        layout.addWidget(grp_scale)

        # 4. Angle Offset, Instrument Geometry & Resolution
        grp_inst = QGroupBox("Angle Offset & Resolution")
        grp_inst.setMinimumSize(0, 0)
        inst_layout = QVBoxLayout(grp_inst)
        inst_layout.setSpacing(5)
        inst_form = QFormLayout()
        self.spin_red_wavelength = QDoubleSpinBox()
        self.spin_red_wavelength.setRange(0.1, 50.0)
        self.spin_red_wavelength.setValue(self.spin_wavelength.value())
        self.spin_red_wavelength.setSingleStep(0.01)
        self.spin_red_wavelength.setDecimals(3)
        self.spin_red_wavelength.setSuffix(" Å")
        self.spin_red_wavelength.setKeyboardTracking(False)
        self.spin_red_wavelength.setAccessibleName("Reduction wavelength in Angstroms")
        self.spin_red_wavelength.setToolTip(
            "Neutron wavelength λ (Å) used for Qz conversion, BKG Qz threshold, resolution σ_Qz, and pySAred .dat export "
            "(always synced with λ on Data & Processing)."
        )
        self.spin_red_wavelength.valueChanged.connect(self._on_red_wavelength_changed)
        self._form_row(inst_form, "Wavelength λ:", self.spin_red_wavelength)

        self.spin_theta_offset = QDoubleSpinBox()
        self.spin_theta_offset.setRange(-10.0, 10.0)
        self.spin_theta_offset.setDecimals(4)
        self.spin_theta_offset.setSingleStep(0.005)
        self.spin_theta_offset.setValue(0.0)
        self.spin_theta_offset.setSuffix(" °")
        self.spin_theta_offset.setKeyboardTracking(False)
        self.spin_theta_offset.setAccessibleName("Incident angle offset theta0 in degrees")
        self.spin_theta_offset.setToolTip("Subtracted from incident angle: θ_corr = θ − θ₀ (pySAred 1.5.3).")
        self._form_row(inst_form, "θ offset (θ₀):", self.spin_theta_offset)

        self.spin_wavelength_res = QDoubleSpinBox()
        self.spin_wavelength_res.setRange(0.0, 0.5)
        self.spin_wavelength_res.setDecimals(4)
        self.spin_wavelength_res.setSingleStep(0.001)
        self.spin_wavelength_res.setValue(0.004)
        self.spin_wavelength_res.setKeyboardTracking(False)
        self.spin_wavelength_res.setAccessibleName("Relative wavelength resolution")
        self.spin_wavelength_res.setToolTip("Relative monochromatic wavelength spread Δλ/λ (SuperADAM default: 0.004).")
        self._form_row(inst_form, "Δλ / λ:", self.spin_wavelength_res)

        self.spin_d1 = QDoubleSpinBox()
        self.spin_d1.setRange(1.0, 20000.0)
        self.spin_d1.setDecimals(1)
        self.spin_d1.setSingleStep(10.0)
        self.spin_d1.setValue(2300.0)
        self.spin_d1.setSuffix(" mm")
        self.spin_d1.setKeyboardTracking(False)
        self.spin_d1.setAccessibleName("Distance from slit S1 to sample in millimeters")
        self.spin_d1.setToolTip("Distance from first collimating slit S1 to sample center (mm).")
        self._form_row(inst_form, "S1 → Sample:", self.spin_d1)

        self.spin_d2 = QDoubleSpinBox()
        self.spin_d2.setRange(0.0, 10000.0)
        self.spin_d2.setDecimals(1)
        self.spin_d2.setSingleStep(10.0)
        self.spin_d2.setValue(290.0)
        self.spin_d2.setSuffix(" mm")
        self.spin_d2.setKeyboardTracking(False)
        self.spin_d2.setAccessibleName("Distance from slit S2 to sample in millimeters")
        self.spin_d2.setToolTip("Distance from second collimating slit S2 to sample center (mm).")
        self._form_row(inst_form, "S2 → Sample:", self.spin_d2)

        self.combo_resolution_mode = configure_compact_combo(QComboBox(), min_chars=10)
        self.combo_resolution_mode.addItem("pySAred (FWHM_proj)", "pysared")
        self.combo_resolution_mode.addItem("Original Sared (0.68)", "sared")
        fit_combo_popup(self.combo_resolution_mode)
        self.combo_resolution_mode.setAccessibleName("Resolution calculation formula")
        self.combo_resolution_mode.setToolTip("Angular resolution model: pySAred (projected FWHM) or Original Sared (0.68 factor).")
        self._form_row(inst_form, "Resolution:", self.combo_resolution_mode)
        inst_layout.addLayout(inst_form)

        self.chk_include_resolution = QCheckBox("Include resolution σ column")
        self.chk_include_resolution.setChecked(True)
        self.chk_include_resolution.setAccessibleName("Include resolution sigma column")
        self.chk_include_resolution.setToolTip("Include the 4th instrumental resolution σ column in exported pySAred .dat files and tables.")
        inst_layout.addWidget(self.chk_include_resolution)
        layout.addWidget(grp_inst)

        # 5. pySAred .dat Export
        grp_export = QGroupBox("pySAred .dat Export")
        grp_export.setMinimumSize(0, 0)
        export_layout = QVBoxLayout(grp_export)
        export_layout.setSpacing(5)
        export_form = QFormLayout()
        self.combo_dat_angle = configure_compact_combo(QComboBox(), min_chars=8)
        self.combo_dat_angle.addItem("Qz (Å⁻¹)", "Qz")
        self.combo_dat_angle.addItem("Degrees (°)", "Degrees")
        self.combo_dat_angle.addItem("Radians (rad)", "Radians")
        fit_combo_popup(self.combo_dat_angle)
        self.combo_dat_angle.setAccessibleName("pySAred dat export angle unit")
        self.combo_dat_angle.setToolTip("Horizontal coordinate unit written to exported pySAred .dat files.")
        self._form_row(export_form, ".dat angle:", self.combo_dat_angle)
        export_layout.addLayout(export_form)

        self.btn_export_dat = QPushButton("Export pySAred .dat…")
        self.btn_export_dat.setAccessibleName("Export pySAred dat files")
        self.btn_export_dat.setToolTip("Write space-delimited 3- or 4-column pySAred .dat file(s) (angle  I  dI  [Resolution]).")
        self.btn_export_dat.clicked.connect(self.export_pysared_dat)
        export_layout.addWidget(self.btn_export_dat)
        layout.addWidget(grp_export)

        # 6. Background Subtraction (2nd ROI) — Advanced
        grp_bkg = QGroupBox("Background Subtraction (2nd ROI)")
        grp_bkg.setMinimumSize(0, 0)
        bkg_layout = QVBoxLayout(grp_bkg)
        bkg_layout.setSpacing(5)
        self.chk_subtract_bkg = QCheckBox("Subtract background (BKG ROI)")
        self.chk_subtract_bkg.setAccessibleName("Subtract background ROI")
        self.chk_subtract_bkg.setToolTip("Subtract integrated counts from the 2nd ROI before monitor/time normalization (pySAred 1.5.3).")
        bkg_layout.addWidget(self.chk_subtract_bkg)
        bkg_form = QFormLayout()
        self.spin_bkg_skip_qz = QDoubleSpinBox()
        self.spin_bkg_skip_qz.setRange(0.0, 2.0)
        self.spin_bkg_skip_qz.setDecimals(4)
        self.spin_bkg_skip_qz.setSingleStep(0.005)
        self.spin_bkg_skip_qz.setValue(0.0)
        self.spin_bkg_skip_qz.setSuffix(" Å⁻¹")
        self.spin_bkg_skip_qz.setKeyboardTracking(False)
        self.spin_bkg_skip_qz.setAccessibleName("Skip background subtraction below Qz")
        self.spin_bkg_skip_qz.setToolTip("Skip background subtraction for points with Qz <= this value (default 0).")
        self._form_row(bkg_form, "Skip Qz ≤:", self.spin_bkg_skip_qz)
        bkg_layout.addLayout(bkg_form)
        self.lbl_red_bkg_bounds = QLabel("BKG X: --")
        self.lbl_red_bkg_bounds.setMinimumWidth(0)
        self.lbl_red_bkg_bounds.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_red_bkg_bounds, "muted", is_dark=self.is_dark_mode)
        bkg_layout.addWidget(self.lbl_red_bkg_bounds)
        self.btn_jump_detector = QPushButton("Edit BKG ROI in Detector Image…")
        self.btn_jump_detector.setAccessibleName("Edit background ROI in Detector Image")
        self.btn_jump_detector.setToolTip("Open the Detector Image tab to position or resize the background ROI.")
        self.btn_jump_detector.clicked.connect(self.jump_to_detector_requested.emit)
        bkg_layout.addWidget(self.btn_jump_detector)
        layout.addWidget(grp_bkg)

        # 7. Sample Curvature — Advanced
        grp_curv = QGroupBox("Sample Curvature (in ROI)")
        grp_curv.setMinimumSize(0, 0)
        curv_layout = QVBoxLayout(grp_curv)
        curv_layout.setSpacing(5)
        curv_form = QFormLayout()
        self.spin_red_curvature = QDoubleSpinBox()
        self.spin_red_curvature.setRange(-1.5, 1.5)
        self.spin_red_curvature.setDecimals(4)
        self.spin_red_curvature.setSingleStep(0.005)
        self.spin_red_curvature.setValue(0.0)
        self.spin_red_curvature.setSuffix(" rad")
        self.spin_red_curvature.setKeyboardTracking(False)
        self.spin_red_curvature.setAccessibleName("Sample curvature shear angle gamma in radians")
        self.spin_red_curvature.setToolTip("Shear angle γ (rad) applied inside the signal (and BKG) ROI per spin state. Synced with 2D Map.")
        self._form_row(curv_form, "Curvature γ:", self.spin_red_curvature)
        curv_layout.addLayout(curv_form)
        self.btn_jump_offspec = QPushButton("Align Fringes in 2D Map…")
        self.btn_jump_offspec.setAccessibleName("Align fringes in 2D Map")
        self.btn_jump_offspec.setToolTip("Open the 2D Map tab to visually align off-specular fringes with curvature γ.")
        self.btn_jump_offspec.clicked.connect(self.jump_to_offspec_requested.emit)
        curv_layout.addWidget(self.btn_jump_offspec)
        layout.addWidget(grp_curv)

        layout.addStretch()

        # Connect reduction controls
        for chk in (self.chk_overillumination, self.chk_show_overill_curve, self.chk_scale_factor,
                    self.chk_include_resolution, self.chk_remove_zeros):
            chk.toggled.connect(self._on_reduction_changed)
        self.chk_subtract_bkg.toggled.connect(self._on_reduction_bkg_toggled)
        self.spin_red_curvature.valueChanged.connect(self._on_reduction_curvature_changed)
        for spin in (self.spin_sample_length, self.spin_bkg_skip_qz, self.spin_scale_factor,
                     self.spin_theta_offset, self.spin_wavelength_res, self.spin_d1, self.spin_d2,
                     self.spin_skip_left, self.spin_skip_right):
            spin.valueChanged.connect(self._on_reduction_changed)
        self.combo_resolution_mode.currentIndexChanged.connect(self._on_reduction_changed)

        self._set_reduction_controls_enabled(False)
        return panel

    def _set_reduction_controls_enabled(self, enabled: bool, *, export_enabled: bool | None = None) -> None:
        for w in (self.btn_copy_reduction, self.btn_reset_reduction,
                  self.chk_overillumination, self.spin_sample_length,
                  self.chk_show_overill_curve, self.chk_subtract_bkg, self.spin_bkg_skip_qz,
                  self.btn_jump_detector, self.spin_red_curvature, self.btn_jump_offspec,
                  self.chk_scale_factor, self.btn_auto_scale, self.spin_theta_offset,
                  self.spin_wavelength_res, self.spin_d1, self.spin_d2,
                  self.combo_resolution_mode, self.chk_include_resolution,
                  self.spin_skip_left, self.spin_skip_right, self.chk_remove_zeros):
            w.setEnabled(enabled)
        self.spin_scale_factor.setEnabled(enabled and self.chk_scale_factor.isChecked())
        exp_on = enabled if export_enabled is None else bool(export_enabled)
        self.combo_dat_angle.setEnabled(exp_on)
        self.btn_export_dat.setEnabled(exp_on)

    @property
    def curve_data_table(self) -> QTableWidget:
        if self._data_table_dirty:
            self._flush_data_table()
        return self._curve_data_table

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._plot_dirty:
            self._plot_dirty = False
            self._update_plot()

    def set_active_scan(self, scan_data: ScanData | None) -> None:
        """Select which scan the Reduction sub-tab edits (per-scan ownership)."""
        self.scan_data = scan_data
        self._sync_reduction_controls()

    def refresh_reduction(self, *, defer_if_hidden: bool = False) -> None:
        """Refresh Reduction tab widgets and re-plot after BKG ROI or curvature edits in other tabs."""
        self._sync_reduction_controls()
        if defer_if_hidden and not self.isVisible():
            self._plot_dirty = True
            return
        self._update_plot()

    def _sync_reduction_controls(self) -> None:
        scan = self.scan_data
        if scan is None:
            self._last_synced_scan_path = None
            self.lbl_red_scan.setText("No active scan")
            self.lbl_red_slits.setText("Slits: --")
            self.lbl_red_bkg_bounds.setText("BKG ROI: --")
            self._set_plateau_feedback("", "muted")
            self._set_reduction_feedback("", "muted")
            self._set_reduction_controls_enabled(False)
            return

        if scan.file_path != self._last_synced_scan_path:
            self._last_synced_scan_path = scan.file_path
            self._set_plateau_feedback("", "muted")
            self._set_reduction_feedback("", "muted")

        if scan.is_reduced:
            self._syncing_reduction_ui = True
            try:
                self.lbl_red_scan.setText(self._format_scan_label(scan))
                info = scan.reduced_info
                ang_txt = f"{info.angle_mode}" if info is not None else "Qz"
                lam_txt = f", λ={info.wavelength:g} Å" if (info is not None and info.wavelength) else ""
                self.lbl_red_slits.setText(
                    f"Pre-reduced pySAred data ({ang_txt}{lam_txt}) — detector reductions already applied."
                )
                self.lbl_red_bkg_bounds.setText("BKG ROI: N/A (pre-reduced)")
            finally:
                self._syncing_reduction_ui = False
            self._set_reduction_controls_enabled(False, export_enabled=True)
            return

        p = scan.reduction_params
        self._syncing_reduction_ui = True
        try:
            self.lbl_red_scan.setText(self._format_scan_label(scan))
            n_pts = len(next(iter(scan.variables.values())).data) if scan.variables else 0
            s1, s2, src = extract_slit_widths(scan, n_pts) if n_pts else (None, None, "unavailable")
            if s1 is not None and s2 is not None:
                pos = (s1 > 0) & (s2 > 0) & np.isfinite(s1) & np.isfinite(s2)
                if np.any(pos):
                    s1_lo, s1_hi = float(np.min(s1[pos])), float(np.max(s1[pos]))
                    s2_lo, s2_hi = float(np.min(s2[pos])), float(np.max(s2[pos]))
                    s1_txt = f"{s1_lo:g}" if abs(s1_hi - s1_lo) < 1e-6 else f"{s1_lo:g}..{s1_hi:g}"
                    s2_txt = f"{s2_lo:g}" if abs(s2_hi - s2_lo) < 1e-6 else f"{s2_lo:g}..{s2_hi:g}"
                    self.lbl_red_slits.setText(f"Slits ({src}): s1h={s1_txt} mm, s2h={s2_txt} mm")
                else:
                    self.lbl_red_slits.setText(f"Slits ({src}): no positive openings")
            else:
                self.lbl_red_slits.setText("Slits: unavailable (s1h/s2h missing)")

            sig_roi = scan.working_detector_roi or scan.detector_roi
            if scan.has_detector_2d and scan.detector_shape and sig_roi is not None:
                _, nx, ny = scan.detector_shape
                sx0, sx1, sy0, sy1 = pixel_bounds(sig_roi, nx, ny)
                bx0, bx1, by0, by1 = resolve_bkg_roi(sig_roi, p.bkg_roi_bounds, p.bkg_x_bounds, nx, ny)
                area_k = roi_area_ratio(sig_roi, (bx0, bx1, by0, by1), nx, ny)
                if abs(area_k - 1.0) > 1e-6 or (by0, by1) != (sy0, sy1):
                    self.lbl_red_bkg_bounds.setText(
                        f"BKG: X [{bx0}..{bx1}], Y [{by0}..{by1}] (k={area_k:.3g})"
                    )
                else:
                    self.lbl_red_bkg_bounds.setText(f"BKG X: [{bx0} .. {bx1}] px")
            elif p.bkg_x_bounds is not None:
                self.lbl_red_bkg_bounds.setText(f"BKG X: [{p.bkg_x_bounds[0]:.0f} .. {p.bkg_x_bounds[1]:.0f}] px")
            else:
                self.lbl_red_bkg_bounds.setText("BKG X: auto [x0 − 2w, x0 − w]")

            self.chk_overillumination.setChecked(bool(p.overillumination))
            self.spin_sample_length.setValue(float(p.sample_length_mm))
            self.chk_show_overill_curve.setChecked(bool(p.show_overillumination_curve))
            self.chk_subtract_bkg.setChecked(bool(p.subtract_background))
            self.spin_bkg_skip_qz.setValue(float(p.bkg_skip_qz))
            self.spin_red_curvature.setValue(float(p.curvature_rad))
            self.chk_scale_factor.setChecked(bool(p.use_scale_factor))
            self.spin_scale_factor.setValue(float(p.scale_factor))
            self.spin_theta_offset.setValue(float(p.theta_offset_deg))
            self.spin_wavelength_res.setValue(float(p.wavelength_resolution))
            self.spin_d1.setValue(float(p.distance_s1_mm))
            self.spin_d2.setValue(float(p.distance_s2_mm))
            idx_res = self.combo_resolution_mode.findData(p.resolution_mode)
            if idx_res >= 0:
                self.combo_resolution_mode.setCurrentIndex(idx_res)
            self.chk_include_resolution.setChecked(bool(p.include_resolution))
            self.spin_skip_left.setValue(int(p.skip_left))
            self.spin_skip_right.setValue(int(p.skip_right))
            self.chk_remove_zeros.setChecked(bool(p.remove_zeros))
        finally:
            self._syncing_reduction_ui = False
        self._set_reduction_controls_enabled(True)

    def _write_reduction_controls_to_scan(self) -> None:
        scan = self.scan_data
        if scan is None:
            return
        p = scan.reduction_params
        p.overillumination = self.chk_overillumination.isChecked()
        p.sample_length_mm = self.spin_sample_length.value()
        p.show_overillumination_curve = self.chk_show_overill_curve.isChecked()
        p.subtract_background = self.chk_subtract_bkg.isChecked()
        p.bkg_skip_qz = self.spin_bkg_skip_qz.value()
        p.curvature_rad = self.spin_red_curvature.value()
        p.use_scale_factor = self.chk_scale_factor.isChecked()
        p.scale_factor = self.spin_scale_factor.value()
        p.theta_offset_deg = self.spin_theta_offset.value()
        p.wavelength_resolution = self.spin_wavelength_res.value()
        p.distance_s1_mm = self.spin_d1.value()
        p.distance_s2_mm = self.spin_d2.value()
        p.resolution_mode = self.combo_resolution_mode.currentData() or "pysared"
        p.include_resolution = self.chk_include_resolution.isChecked()
        p.skip_left = self.spin_skip_left.value()
        p.skip_right = self.spin_skip_right.value()
        p.remove_zeros = self.chk_remove_zeros.isChecked()
        self.spin_scale_factor.setEnabled(p.use_scale_factor)

    def _on_reduction_changed(self, *_args) -> None:
        if self._syncing_reduction_ui or self.scan_data is None:
            return
        self._write_reduction_controls_to_scan()
        self.reduction_params_changed.emit(self.scan_data.file_path)
        self._update_plot()

    def _on_reduction_bkg_toggled(self, checked: bool) -> None:
        if self._syncing_reduction_ui or self.scan_data is None:
            return
        p = self.scan_data.reduction_params
        p.subtract_background = bool(checked)
        if checked and self.scan_data.has_detector_2d and self.scan_data.detector_shape:
            roi = self.scan_data.working_detector_roi or self.scan_data.detector_roi
            if roi is not None:
                _, nx, ny = self.scan_data.detector_shape
                if p.bkg_x_bounds is None:
                    p.bkg_x_bounds = default_bkg_x_bounds(roi[0], roi[1], nx=int(nx))
                if p.bkg_roi_bounds is None:
                    bx0, bx1, by0, by1 = resolve_bkg_roi(roi, None, p.bkg_x_bounds, nx, ny)
                    p.bkg_roi_bounds = (float(bx0), float(bx1), float(by0), float(by1))
        self.scan_data.working_bkg_counts = None
        self._sync_reduction_controls()
        self.background_toggled.emit(self.scan_data.file_path)
        self._update_plot()

    def _on_auto_plateau_scale(self) -> None:
        """Automatically estimate the pre-critical-edge plateau scale factor (R -> 1)."""
        scan = self.scan_data
        if scan is None:
            return
        if scan.is_reduced:
            self._set_plateau_feedback("Pre-reduced pySAred data is already scaled.", "muted")
            return
        p = scan.reduction_params
        y_key = self.combo_y.currentData()
        if not y_key or y_key not in scan.variables:
            y_key = "ROI_Counts" if "ROI_Counts" in scan.variables else next(iter(scan.variables), None)
        if not y_key:
            return

        th_var = scan.variables.get("th")
        if th_var is None:
            self._set_plateau_feedback("Auto plateau needs an incident-angle (th) channel.", "warning")
            return

        y_var = scan.variables[y_key]
        raw_y, bkg_counts, bkg_area_ratio, _ = self._effective_roi_and_bkg_counts(scan, y_key)
        th_raw = np.asarray(th_var.data, dtype=float)
        if th_raw.shape != raw_y.shape:
            self._set_plateau_feedback("Auto plateau skipped: th length differs from Y channel.", "warning")
            return

        norm_mode = self.combo_norm.currentData() or "raw"
        mon_var = scan.variables.get("Monitor1")
        time_var = scan.variables.get("Count", scan.variables.get("Time"))
        s1_mm, s2_mm, _ = extract_slit_widths(scan, len(raw_y))

        p_eval = p.clone()
        p_eval.use_scale_factor = False
        p_eval.scale_factor = 1.0

        try:
            result = reduce_counts_pysared(
                raw_y, norm_mode,
                monitor=mon_var.data if mon_var is not None else None,
                time=time_var.data if time_var is not None else None,
                count_data=is_count_channel(y_var.name, y_var.unit),
                variance=y_var.variance,
                monitor_variance=mon_var.variance if mon_var is not None else None,
                sigma_level=self.combo_sigma.currentData() or 1,
                reference_monitor_rate=self.spin_reference_rate.value(),
                numerator_is_monitor=y_key == "Monitor1",
                input_units=y_var.unit,
                theta_deg=th_raw,
                wavelength_angstrom=self.spin_wavelength.value(),
                s1_mm=s1_mm,
                s2_mm=s2_mm,
                bkg_counts=bkg_counts,
                bkg_area_ratio=bkg_area_ratio,
                params=p_eval,
            )
        except ValueError as err:
            self._set_plateau_feedback(f"Auto plateau failed: {err}", "warning")
            return

        th_corr = th_raw - float(p.theta_offset_deg)
        q_vals = compute_q(th_corr, self.spin_wavelength.value())
        base_valid = result.valid & np.isfinite(q_vals) & np.isfinite(result.values)
        spin_mode = self.combo_spin.currentData() or "split"
        f_var = scan.variables.get("Flipper1")
        f2_var = scan.variables.get("Flipper2")
        wf = getattr(scan, "written_frames", None)
        if wf is not None and len(wf) == len(raw_y) and np.any(wf):
            base_valid &= np.asarray(wf, dtype=bool)
        curves: list[tuple[np.ndarray, np.ndarray]] = []
        f_data = (
            np.asarray(f_var.data, dtype=float)
            if (f_var is not None and len(f_var.data) == len(raw_y))
            else None
        )
        f2_data = (
            np.asarray(f2_var.data, dtype=float)
            if (f2_var is not None and len(f2_var.data) == len(raw_y))
            else None
        )

        def _collect_channel(mask: np.ndarray) -> None:
            if not np.any(mask):
                return
            cq = q_vals[mask]
            cy = result.values[mask]
            order = np.argsort(cq, kind="stable")
            cq = cq[order]
            cy = cy[order]
            keep = trim_curve_mask(len(cq), cy, skip_left=p.skip_left, skip_right=p.skip_right, remove_zeros=True)
            cq = cq[keep]
            cy = cy[keep]
            pos = cy > 0.0
            if np.any(pos):
                curves.append((cq[pos], cy[pos]))

        is_4ch = has_four_channel_flippers(f_data, f2_data, written=wf)
        is_2ch = has_two_channel_flipper(f_data, written=wf)
        if f_data is not None and is_4ch:
            # Only NSF channels (uu, dd) exhibit the R = 1 total-reflection plateau,
            # even when spin_mode == "all" so weak SF channels never drag down R = 1.
            nsf_masks = []
            if spin_mode in ("all", "split", "nsf", "flipper1", "uu"):
                nsf_masks.append(base_valid & (f_data == 1) & (f2_data == 1))
            if spin_mode in ("all", "split", "nsf", "flipper0", "dd"):
                nsf_masks.append(base_valid & (f_data == 0) & (f2_data == 0))
            for m in nsf_masks:
                _collect_channel(m)
        elif f_data is not None and spin_mode != "all" and is_2ch:
            states = (
                (0, 1)
                if spin_mode in ("split", "nsf")
                else ((0,) if spin_mode in ("flipper0", "dd") else ((1,) if spin_mode in ("flipper1", "uu") else ()))
            )
            for st in states:
                _collect_channel(base_valid & (f_data == st))
        else:
            _collect_channel(base_valid)

        try:
            est = estimate_multi_curve_plateau_scale(curves)
        except ValueError as err:
            self._set_plateau_feedback(f"Auto plateau unavailable: {err}", "warning")
            return

        p.scale_factor = float(est.scale_factor)
        p.use_scale_factor = True
        self._sync_reduction_controls()
        note = est.note
        if not p.overillumination and "overillumination" not in note.lower():
            note += " (overillumination is off)"
        role = "warning" if (est.is_sloped or not p.overillumination) else "info"
        self._set_plateau_feedback(note, role)
        self.reduction_params_changed.emit(scan.file_path)
        self._update_plot()

    def _on_reduction_curvature_changed(self, value: float) -> None:
        if self._syncing_reduction_ui or self.scan_data is None:
            return
        self.scan_data.reduction_params.curvature_rad = float(value)
        self.curvature_changed.emit(self.scan_data.file_path)
        self._update_plot()

    def _reset_active_reduction(self) -> None:
        """Reset the active raw scan's ReductionParams to defaults while syncing 2D Map & Detector Image."""
        scan = self.scan_data
        if scan is None or scan.is_reduced:
            return
        new_params = ReductionParams()
        if scan.has_detector_2d and scan.detector_shape is not None:
            roi = scan.working_detector_roi or scan.detector_roi
            if roi is not None:
                _, nx, ny = scan.detector_shape
                new_params.bkg_x_bounds = default_bkg_x_bounds(roi[0], roi[1], nx=int(nx))
                bx0, bx1, by0, by1 = resolve_bkg_roi(roi, None, new_params.bkg_x_bounds, nx, ny)
                new_params.bkg_roi_bounds = (float(bx0), float(bx1), float(by0), float(by1))
        scan.reduction_params = new_params
        scan.working_bkg_counts = None
        self._set_plateau_feedback("", "muted")
        self._sync_reduction_controls()
        self._set_reduction_feedback("Reset reduction settings to defaults.", "info")
        self.curvature_changed.emit(scan.file_path)
        self.background_toggled.emit(scan.file_path)
        self._update_plot()

    def _copy_reduction_to_checked(self) -> None:
        """Explicitly clone the active scan's reduction settings onto all other checked raw scans."""
        src = self.scan_data
        if src is None or src.is_reduced:
            return
        self._write_reduction_controls_to_scan()
        if self._has_explicit_overlay_keys:
            keys = list(self._overlay_keys)
        else:
            keys = [
                self.list_datasets.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.list_datasets.count())
                if self.list_datasets.item(i).checkState() == Qt.CheckState.Checked
            ]
        targets: list[ScanData] = []
        skipped_reduced = 0
        for k in keys:
            target = self.loaded_scans.get(k)
            if target is None or target is src:
                continue
            if target.is_reduced:
                skipped_reduced += 1
                continue
            targets.append(target)

        if not targets:
            msg = (
                f"No other raw scans checked ({skipped_reduced} pre-reduced scan(s) skipped)."
                if skipped_reduced
                else "No other raw scans checked."
            )
            self._set_reduction_feedback(msg, "warning")
            return

        for target in targets:
            target.reduction_params = src.reduction_params.clone()
            target.working_bkg_counts = None

        n = len(targets)
        skip_note = f" ({skipped_reduced} pre-reduced skipped)" if skipped_reduced else ""
        self._set_reduction_feedback(f"Copied reduction settings to {n} checked scan(s){skip_note}.", "success")
        self.reduction_params_changed.emit(src.file_path)
        self._update_plot()

    def _effective_roi_and_bkg_counts(
        self, scan: ScanData, y_key: str,
    ) -> tuple[np.ndarray, np.ndarray | None, float, list[str]]:
        """Return ``(signal_counts, bkg_counts, bkg_area_ratio, notes)`` for per-scan curvature and BKG ROI."""
        notes: list[str] = []
        raw_y = np.asarray(scan.variables[y_key].data, dtype=float)
        p = scan.reduction_params

        if y_key != "ROI_Counts":
            if p.subtract_background:
                notes.append("BKG ROI subtraction applies to ROI_Counts only.")
            if abs(p.curvature_rad) > 0.0:
                notes.append("Sample curvature applies to ROI_Counts only.")
            return raw_y, None, 1.0, notes

        if not scan.has_detector_2d or scan.detector_shape is None:
            return raw_y, scan.working_bkg_counts if p.subtract_background else None, 1.0, notes

        _, nx, ny = scan.detector_shape
        record = scan.working_roi_record
        is_tracked = record is not None and record.mode == "tracked"
        roi = scan.working_detector_roi or scan.detector_roi
        if roi is None:
            return raw_y, scan.working_bkg_counts if p.subtract_background else None, 1.0, notes

        sx0, sx1, sy0, sy1 = pixel_bounds(roi, nx, ny)
        bx0, bx1, by0, by1 = resolve_bkg_roi(roi, p.bkg_roi_bounds, p.bkg_x_bounds, nx, ny)
        if p.subtract_background:
            if p.bkg_x_bounds is None:
                p.bkg_x_bounds = (float(bx0), float(bx1))
            if p.bkg_roi_bounds is None:
                p.bkg_roi_bounds = (float(bx0), float(bx1), float(by0), float(by1))
        area_ratio = roi_area_ratio(roi, (bx0, bx1, by0, by1), nx, ny) if p.subtract_background else 1.0
        same_y = (by0 == sy0 and by1 == sy1)
        x_disjoint = (bx1 <= sx0 or sx1 <= bx0)

        # Curvature correction path (requires fixed ROI and cached Y-integrated detector strip)
        if abs(p.curvature_rad) > 0.0:
            if is_tracked:
                notes.append("Sample curvature skipped: requires a fixed ROI (tracked ROI active).")
            else:
                reader = self.reader_provider(scan.file_path)
                y_map = scan.roi_y_map_cache if scan.roi_y_map_bounds == (sy0, sy1) else None
                if y_map is None and reader is not None:
                    y_map = reader.compute_y_integrated_map((float(sy0), float(sy1)))
                    if y_map is not None:
                        scan.roi_y_map_cache = y_map
                        scan.roi_y_map_bounds = (sy0, sy1)
                if y_map is None:
                    notes.append("Sample curvature unavailable: detector volume could not be read.")
                else:
                    flipper = scan.variables["Flipper1"].data if "Flipper1" in scan.variables else None
                    flipper2 = scan.variables["Flipper2"].data if "Flipper2" in scan.variables else None
                    bkg_in_same_pass = bool(p.subtract_background and same_y and x_disjoint)
                    try:
                        warped = apply_curvature_by_spin(
                            y_map.counts, flipper, y_map.written,
                            p.curvature_rad, (sx0, sx1),
                            bkg_x_bounds=(bx0, bx1) if bkg_in_same_pass else None,
                            flipper2=flipper2,
                        )
                        curv_y = np.sum(warped[:, sx0:sx1], axis=1, dtype=float)
                        curv_bkg = None
                        if p.subtract_background:
                            if bkg_in_same_pass:
                                curv_bkg = np.sum(warped[:, bx0:bx1], axis=1, dtype=float)
                            elif same_y:
                                warped_bkg = apply_curvature_by_spin(
                                    y_map.counts, flipper, y_map.written,
                                    p.curvature_rad, (bx0, bx1), bkg_x_bounds=None,
                                    flipper2=flipper2,
                                )
                                curv_bkg = np.sum(warped_bkg[:, bx0:bx1], axis=1, dtype=float)
                            elif reader is not None:
                                bkg_y_map = reader.compute_y_integrated_map((float(by0), float(by1)))
                                if bkg_y_map is not None:
                                    warped_bkg = apply_curvature_by_spin(
                                        bkg_y_map.counts, flipper, bkg_y_map.written,
                                        p.curvature_rad, (bx0, bx1), bkg_x_bounds=None,
                                        flipper2=flipper2,
                                    )
                                    curv_bkg = np.sum(warped_bkg[:, bx0:bx1], axis=1, dtype=float)
                        return curv_y, curv_bkg, area_ratio, notes
                    except ValueError as err:
                        notes.append(f"Sample curvature skipped: {err}")

        # Zero-curvature path: use fast cached/computed BKG ROI counts if BKG subtraction is enabled
        bkg_counts = None
        if p.subtract_background:
            if scan.working_bkg_counts is not None and len(scan.working_bkg_counts) == len(raw_y):
                bkg_counts = scan.working_bkg_counts
            elif same_y and scan.roi_y_map_cache is not None and scan.roi_y_map_bounds == (sy0, sy1):
                bkg_counts = np.sum(scan.roi_y_map_cache.counts[:, bx0:bx1], axis=1, dtype=float)
                scan.working_bkg_counts = bkg_counts
            else:
                reader = self.reader_provider(scan.file_path)
                if reader is not None:
                    bkg_counts = reader.compute_full_scan_roi((float(bx0), float(bx1), float(by0), float(by1)))
                    scan.working_bkg_counts = bkg_counts

        return raw_y, bkg_counts, area_ratio, notes

    def _format_scan_label(self, scan: ScanData) -> str:
        name = scan.display_name or (Path(scan.file_path).name if scan.file_path else "Scan")
        run_str = f"#{scan.metadata.run_number}" if scan.metadata.run_number else ""
        sub_str = f" - {scan.metadata.subtitle}" if scan.metadata.subtitle else ""
        if run_str:
            return f"{name} ({run_str}{sub_str})"
        return f"{name}{sub_str}"

    def set_overlay_keys(self, keys: list[str]) -> None:
        """Set list of file path keys to overlay in the plot."""
        self._overlay_keys = list(keys)
        self._has_explicit_overlay_keys = True
        self.list_datasets.blockSignals(True)
        for i in range(self.list_datasets.count()):
            item = self.list_datasets.item(i)
            k = item.data(Qt.ItemDataRole.UserRole)
            item.setCheckState(Qt.CheckState.Checked if k in self._overlay_keys else Qt.CheckState.Unchecked)
        self.list_datasets.blockSignals(False)
        self._update_plot()

    def _select_all_datasets(self) -> None:
        self.list_datasets.blockSignals(True)
        for i in range(self.list_datasets.count()):
            self.list_datasets.item(i).setCheckState(Qt.CheckState.Checked)
        self.list_datasets.blockSignals(False)
        self._overlay_keys = list(self.loaded_scans.keys())
        self._has_explicit_overlay_keys = True
        self._update_plot()

    def _select_none_datasets(self) -> None:
        self.list_datasets.blockSignals(True)
        for i in range(self.list_datasets.count()):
            self.list_datasets.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.list_datasets.blockSignals(False)
        self._overlay_keys = []
        self._has_explicit_overlay_keys = True
        self._update_plot()

    def _on_dataset_item_changed(self, item: QListWidgetItem) -> None:
        checked: list[str] = []
        for i in range(self.list_datasets.count()):
            it = self.list_datasets.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                k = it.data(Qt.ItemDataRole.UserRole)
                if k:
                    checked.append(k)
        self._overlay_keys = checked
        self._has_explicit_overlay_keys = True
        self._update_plot()

    def add_scan(self, scan_data: ScanData, make_checked: bool = True, make_active: bool = True) -> None:
        """Add or update a scan dataset in the multi-dataset overlay manager."""
        key = str(scan_data.file_path) if scan_data.file_path else f"scan_{len(self.loaded_scans)+1}"
        self.loaded_scans[key] = scan_data
        if make_active or self.scan_data is None:
            self.scan_data = scan_data

        if make_checked and key not in self._overlay_keys:
            self._overlay_keys.append(key)

        # Update or insert list item for backward compatibility
        self.list_datasets.blockSignals(True)
        found_item: QListWidgetItem | None = None
        for i in range(self.list_datasets.count()):
            it = self.list_datasets.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                found_item = it
                break

        if found_item is None:
            item = QListWidgetItem(self._format_scan_label(scan_data))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if make_checked else Qt.CheckState.Unchecked)
            self.list_datasets.addItem(item)
        else:
            found_item.setText(self._format_scan_label(scan_data))
            if make_checked:
                found_item.setCheckState(Qt.CheckState.Checked)

        self.list_datasets.blockSignals(False)

        self._sync_reduction_controls()
        self._refresh_axis_combos()
        self._update_plot()

    def remove_scan(self, file_path: str) -> None:
        """Remove a scan dataset from the multi-dataset overlay manager."""
        key = str(file_path)
        if key in self.loaded_scans:
            del self.loaded_scans[key]

        if key in self._overlay_keys:
            self._overlay_keys.remove(key)

        self.list_datasets.blockSignals(True)
        for i in range(self.list_datasets.count()):
            it = self.list_datasets.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.list_datasets.takeItem(i)
                break
        self.list_datasets.blockSignals(False)

        if self.scan_data and (str(self.scan_data.file_path) == key):
            self.scan_data = next(iter(self.loaded_scans.values())) if self.loaded_scans else None

        self._sync_reduction_controls()
        self._refresh_axis_combos()
        self._update_plot()

    def clear_scans(self) -> None:
        """Clear all loaded scans and reset chart."""
        self.loaded_scans.clear()
        self.scan_data = None
        self._overlay_keys.clear()
        self._has_explicit_overlay_keys = False
        self.list_datasets.blockSignals(True)
        self.list_datasets.clear()
        self.list_datasets.blockSignals(False)
        self._sync_reduction_controls()
        self._refresh_axis_combos()
        self._update_plot()

    def set_data(self, scan_data: ScanData, select_y: str | None = None) -> None:
        """Load parsed scan data and configure axis choices (backward-compatible)."""
        self.add_scan(scan_data, make_checked=True, make_active=True)
        if select_y and self.combo_y.findData(select_y) >= 0:
            self.combo_y.setCurrentIndex(self.combo_y.findData(select_y))
            self._update_plot()

    def _refresh_axis_combos(self) -> None:
        if getattr(self, "_defer_plot", False):
            return
        prev_x = self.combo_x.currentData()
        prev_y = self.combo_y.currentData()

        self.combo_x.blockSignals(True)
        self.combo_y.blockSignals(True)
        self.combo_x.clear()
        self.combo_y.clear()

        if not self.loaded_scans:
            self.combo_x.blockSignals(False)
            self.combo_y.blockSignals(False)
            self._refresh_legend_param_combo()
            return

        all_vars: dict[str, Any] = {}
        has_th = False
        has_tth = False
        has_polarized = False
        all_reduced = bool(self.loaded_scans) and all(s.is_reduced for s in self.loaded_scans.values())

        for scan in self.loaded_scans.values():
            if "th" in scan.variables:
                has_th = True
            if "tth" in scan.variables:
                has_tth = True
            if detect_scan_polarization_mode(scan) != "nr":
                has_polarized = True
            for k, v in scan.variables.items():
                if k not in all_vars:
                    all_vars[k] = v

        if has_th or any(s.is_reduced for s in self.loaded_scans.values()):
            self.combo_x.addItem("th (Incident Angle, deg)", "th")
            self.combo_x.addItem("Q (Momentum Transfer, Å⁻¹)", "Q")
        if has_tth:
            self.combo_x.addItem("tth (Two-Theta, deg)", "tth")
        self.combo_x.addItem("Point Index", "index")

        for name, var in all_vars.items():
            if name not in ("th", "tth", "Qz"):
                lbl = f"{name} ({var.label})" if var.label and var.label != name else name
                if var.unit:
                    lbl += f" [{var.unit}]"
                self.combo_x.addItem(lbl, name)

        y_keys = list(all_vars.keys())
        for priority_key in ("Reflectivity", "ROI_Counts"):
            if priority_key in y_keys:
                y_keys.remove(priority_key)
                y_keys.insert(0, priority_key)

        for name in y_keys:
            var = all_vars[name]
            lbl = f"{name} ({var.label})" if var.label and var.label != name else name
            if var.unit:
                lbl += f" [{var.unit}]"
            self.combo_y.addItem(lbl, name)

        prefer_q = False
        if all_reduced:
            ref_scan = self.scan_data if (self.scan_data and self.scan_data.is_reduced) else next(iter(self.loaded_scans.values()))
            prefer_q = bool(ref_scan.reduced_info is not None and ref_scan.reduced_info.angle_mode == "Qz")

        if prev_x and self.combo_x.findData(prev_x) >= 0:
            self.combo_x.setCurrentIndex(self.combo_x.findData(prev_x))
        elif prefer_q and self.combo_x.findData("Q") >= 0:
            self.combo_x.setCurrentIndex(self.combo_x.findData("Q"))
        elif has_th:
            self.combo_x.setCurrentIndex(self.combo_x.findData("th"))

        if prev_y and self.combo_y.findData(prev_y) >= 0:
            self.combo_y.setCurrentIndex(self.combo_y.findData(prev_y))
        elif all_reduced and "Reflectivity" in all_vars:
            self.combo_y.setCurrentIndex(self.combo_y.findData("Reflectivity"))
        elif "ROI_Counts" in all_vars:
            self.combo_y.setCurrentIndex(self.combo_y.findData("ROI_Counts"))
        elif "Detector1" in all_vars:
            self.combo_y.setCurrentIndex(self.combo_y.findData("Detector1"))
        elif "Reflectivity" in all_vars:
            self.combo_y.setCurrentIndex(self.combo_y.findData("Reflectivity"))

        if not has_polarized and self.combo_spin.currentData() not in ("split", "all"):
            with QSignalBlocker(self.combo_spin):
                self.combo_spin.setCurrentIndex(0)
        self.combo_spin.setEnabled(has_polarized)
        self.combo_spin.setToolTip(
            "Split curves by spin state (u/d or uu/ud/dd/du), combine all points, or show specific polarization channels."
            if has_polarized
            else "Unpolarized / NR scan(s) — no active flipper switching detected."
        )

        fit_combo_popup(self.combo_x)
        fit_combo_popup(self.combo_y)
        self.combo_x.blockSignals(False)
        self.combo_y.blockSignals(False)
        self._refresh_legend_param_combo()

        # Keep toolbar Q/θ symbol and wavelength widget synced after programmatic selection
        is_q = self.combo_x.currentData() == "Q"
        self.lbl_wavelength.setVisible(is_q)
        self.spin_wavelength.setVisible(is_q)
        self.btn_toggle_q.blockSignals(True)
        self.btn_toggle_q.setChecked(is_q)
        self._set_x_symbol("Q" if is_q else "θ")
        self.btn_toggle_q.blockSignals(False)

    def update_roi_counts(
        self,
        roi_counts: np.ndarray,
        roi_bounds: tuple[float, float, float, float],
        file_path: str | None = None,
    ) -> None:
        """Update or insert ROI_Counts variable on the specified (or active) scan and re-plot."""
        target_scan: ScanData | None = None
        if file_path and file_path in self.loaded_scans:
            target_scan = self.loaded_scans[file_path]
        elif self.scan_data:
            target_scan = self.scan_data
        elif self.loaded_scans:
            target_scan = next(iter(self.loaded_scans.values()))

        if target_scan is None:
            return

        from pySAview.core.models import ScanVariable
        target_scan.working_detector_roi = tuple(roi_bounds)
        target_scan.working_bkg_counts = None
        target_scan.variables["ROI_Counts"] = ScanVariable(
            index=len(target_scan.variables),
            name="ROI_Counts",
            label="User ROI",
            unit="counts",
            property="Integrated ROI",
            axis=0,
            is_scanned=False,
            data=roi_counts,
        )
        self._refresh_axis_combos()
        self._sync_reduction_controls()
        if self.combo_y.findData("ROI_Counts") >= 0:
            self.combo_y.setCurrentIndex(self.combo_y.findData("ROI_Counts"))
        self._update_plot()

    @staticmethod
    def _make_log_tool_button(label: str, tooltip: str) -> QPushButton:
        """Compact text-labelled toolbar toggle button for logarithmic axis scaling."""
        button = QPushButton(label)
        button.setToolTip(tooltip)
        button.setAccessibleName(label)
        button.setCheckable(True)
        button.setProperty("role", "log-toggle")
        button.setMinimumHeight(30)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        button.resize(max(44, button.sizeHint().width()), 30)
        return button

    def _apply_log_button_styles(self) -> None:
        """Apply theme-aware high-contrast styling (without hardcoded font-size) to Log Y / Log X."""
        if self.is_dark_mode:
            style = (
                "QPushButton {"
                " background-color: #1e293b;"
                " color: #cbd5e1;"
                " border: 1.5px solid #475569;"
                " border-radius: 6px;"
                " padding: 2px 10px;"
                " min-width: 36px;"
                " font-weight: 600;"
                "}"
                "QPushButton:hover {"
                " background-color: #334155;"
                " color: #f8fafc;"
                " border-color: #64748b;"
                "}"
                "QPushButton:focus {"
                " border: 2px solid #38bdf8;"
                "}"
                "QPushButton:pressed {"
                " background-color: #475569;"
                " color: #ffffff;"
                "}"
                "QPushButton:checked {"
                " background-color: #0369a1;"
                " color: #ffffff;"
                " border: 1.5px solid #38bdf8;"
                "}"
                "QPushButton:checked:hover {"
                " background-color: #0284c7;"
                " color: #ffffff;"
                " border-color: #7dd3fc;"
                "}"
                "QPushButton:checked:focus {"
                " border: 2px solid #f8fafc;"
                "}"
                "QPushButton:disabled {"
                " background-color: #0f172a;"
                " color: #64748b;"
                " border-color: #1e293b;"
                "}"
            )
        else:
            style = (
                "QPushButton {"
                " background-color: #ffffff;"
                " color: #334155;"
                " border: 1.5px solid #cbd5e1;"
                " border-radius: 6px;"
                " padding: 2px 10px;"
                " min-width: 36px;"
                " font-weight: 600;"
                "}"
                "QPushButton:hover {"
                " background-color: #f1f5f9;"
                " color: #0f172a;"
                " border-color: #94a3b8;"
                "}"
                "QPushButton:focus {"
                " border: 2px solid #0284c7;"
                "}"
                "QPushButton:pressed {"
                " background-color: #e2e8f0;"
                " color: #0f172a;"
                "}"
                "QPushButton:checked {"
                " background-color: #0369a1;"
                " color: #ffffff;"
                " border: 1.5px solid #075985;"
                "}"
                "QPushButton:checked:hover {"
                " background-color: #075985;"
                " color: #ffffff;"
                " border-color: #0c4a6e;"
                "}"
                "QPushButton:checked:focus {"
                " border: 2px solid #0f172a;"
                "}"
                "QPushButton:disabled {"
                " background-color: #f1f5f9;"
                " color: #64748b;"
                " border-color: #e2e8f0;"
                "}"
            )
        for btn in (self.btn_tool_log_y, self.btn_tool_log_x):
            btn.setStyleSheet(style)

    def _apply_channel_filter_styles(self) -> None:
        """Apply theme-aware styling to the compact Auto | NR | 2 | 4 | All channel style toggle bar."""
        if self.is_dark_mode:
            style = (
                "QPushButton {"
                " background-color: #1e293b;"
                " color: #cbd5e1;"
                " border: 1px solid #475569;"
                " border-radius: 5px;"
                " padding: 2px 6px;"
                " font-weight: 600;"
                "}"
                "QPushButton:hover {"
                " background-color: #334155;"
                " color: #f8fafc;"
                " border-color: #64748b;"
                "}"
                "QPushButton:focus {"
                " border: 2px solid #38bdf8;"
                "}"
                "QPushButton:checked {"
                " background-color: #0369a1;"
                " color: #ffffff;"
                " border: 1px solid #38bdf8;"
                "}"
                "QPushButton:checked:hover {"
                " background-color: #0284c7;"
                " color: #ffffff;"
                " border-color: #7dd3fc;"
                "}"
                "QPushButton:checked:focus {"
                " border: 2px solid #f8fafc;"
                "}"
            )
        else:
            style = (
                "QPushButton {"
                " background-color: #ffffff;"
                " color: #334155;"
                " border: 1px solid #cbd5e1;"
                " border-radius: 5px;"
                " padding: 2px 6px;"
                " font-weight: 600;"
                "}"
                "QPushButton:hover {"
                " background-color: #f1f5f9;"
                " color: #0f172a;"
                " border-color: #94a3b8;"
                "}"
                "QPushButton:focus {"
                " border: 2px solid #0284c7;"
                "}"
                "QPushButton:checked {"
                " background-color: #0369a1;"
                " color: #ffffff;"
                " border: 1px solid #075985;"
                "}"
                "QPushButton:checked:hover {"
                " background-color: #075985;"
                " color: #ffffff;"
                " border-color: #0c4a6e;"
                "}"
                "QPushButton:checked:focus {"
                " border: 2px solid #0f172a;"
                "}"
            )
        for btn in self.spin_style_filter_buttons.values():
            btn.setStyleSheet(style)

    def set_spin_style_filter(self, mode: str) -> None:
        """Select which channel style groups are visible in Chart Display Options ('auto', 'nr', '2ch', '4ch', 'all')."""
        if mode not in self.spin_style_filter_buttons:
            return
        self._spin_style_filter_mode = mode
        btn = self.spin_style_filter_buttons[mode]
        if not btn.isChecked():
            with QSignalBlocker(btn):
                btn.setChecked(True)
        self._update_spin_style_visibility()

    def _visible_spin_style_families(self) -> set[str]:
        """Return the set of style group keys ('nr', 'd', 'u', 'ud', 'du') to display."""
        mode = self._spin_style_filter_mode
        if mode == "nr":
            return {"nr"}
        if mode == "2ch":
            return {"d", "u"}
        if mode == "4ch":
            return {"d", "u", "ud", "du"}
        if mode == "all":
            return set(self.spin_style_groups.keys())

        # 'auto': follow currently plotted curve families first
        active = {
            fam
            for fam in (spin_style_family(c.spin) for c in self._current_curves)
            if fam in self.spin_style_groups
        }
        if active:
            return active

        # Fallback when no curves are currently drawn (e.g. all unchecked or empty filter)
        if not self.loaded_scans:
            return set(self.spin_style_groups.keys())
        if self.combo_spin.currentData() == "all":
            return {"nr"}
        inferred: set[str] = set()
        for scan in self.loaded_scans.values():
            pol = detect_scan_polarization_mode(scan)
            if pol == "4ch":
                inferred.update(("d", "u", "ud", "du"))
            elif pol == "2ch":
                inferred.update(("d", "u"))
            else:
                inferred.add("nr")
        return inferred or set(self.spin_style_groups.keys())

    def _update_spin_style_visibility(self) -> None:
        """Show only relevant channel style QGroupBoxes without resetting hidden style preferences."""
        visible = self._visible_spin_style_families()
        for spin, group in self.spin_style_groups.items():
            group.setVisible(spin in visible)

    def _refresh_semantic_labels(self) -> None:
        """Refresh all semantic label colors for the current Light/Dark theme."""
        set_semantic_role(self.lbl_title, "title", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_coords, "muted", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_processing, "warning", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_data_title, "section-title", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_uncertainty_info, "muted", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_red_scan, "accent", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_red_slits, "muted", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_red_bkg_bounds, "muted", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_plateau_info, self._plateau_info_role, is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_red_feedback, self._red_feedback_role, is_dark=self.is_dark_mode)

    def set_theme(self, is_dark: bool) -> None:
        """Update chart styling, semantic labels, previews, and combo popups for theme/font changes."""
        self.is_dark_mode = is_dark
        self._refresh_semantic_labels()
        self._update_palette_previews()
        self.btn_reset.setIcon(icons.get_icon("maximize", is_dark=is_dark))
        self.btn_pan.setIcon(icons.get_icon("hand", is_dark=is_dark))
        self.btn_box_zoom.setIcon(icons.get_icon("box_select", is_dark=is_dark))
        self.btn_zoom_in.setIcon(icons.get_icon("zoom_in", is_dark=is_dark))
        self.btn_zoom_out.setIcon(icons.get_icon("zoom_out", is_dark=is_dark))
        self.btn_reset_view.setIcon(icons.get_icon("maximize", is_dark=is_dark))
        self._apply_log_button_styles()
        self._apply_channel_filter_styles()
        self.btn_export_plot.setIcon(icons.get_icon("download", is_dark=is_dark))
        self._set_x_symbol(getattr(self, "_x_symbol", "θ"))
        refresh_combo_popups(self)
        self._last_axis_font_key = None
        apply_plot_theme(self.plot_widget, is_dark)
        self._apply_chart_display(force=True)
        self._update_plot()

    def _set_x_symbol(self, symbol: str) -> None:
        """Show the current X axis (θ or Q) as an icon in the toolbar colour scheme."""
        self._x_symbol = symbol
        self.btn_toggle_q.setIcon(icons.get_text_icon(symbol, is_dark=self.is_dark_mode))
        self.btn_toggle_q.setAccessibleName(f"X axis: {symbol}")

    def _toggle_theta_q(self) -> None:
        """Quickly toggle horizontal axis between Incident Angle θ and Momentum Transfer Q."""
        cur_x = self.combo_x.currentData()
        target = "th" if cur_x == "Q" else "Q"
        idx = self.combo_x.findData(target)
        if idx >= 0:
            self.combo_x.setCurrentIndex(idx)
        else:
            fallback = self.combo_x.findData("th" if target == "Q" else "Q")
            if fallback >= 0:
                self.combo_x.setCurrentIndex(fallback)
            else:
                self.btn_toggle_q.blockSignals(True)
                self.btn_toggle_q.setChecked(False)
                self.btn_toggle_q.blockSignals(False)

    def _set_mouse_mode_pan(self) -> None:
        self.btn_pan.setChecked(True)
        self.plot_widget.getViewBox().setMouseMode(pg.ViewBox.PanMode)

    def _set_mouse_mode_box_zoom(self) -> None:
        self.btn_box_zoom.setChecked(True)
        self.plot_widget.getViewBox().setMouseMode(pg.ViewBox.RectMode)

    def _zoom_in(self) -> None:
        self.plot_widget.getViewBox().scaleBy((0.7, 0.7))

    def _zoom_out(self) -> None:
        self.plot_widget.getViewBox().scaleBy((1.4, 1.4))

    def _on_tool_log_y_toggled(self, checked: bool) -> None:
        self.chk_log_y.setChecked(checked)

    def _on_tool_log_x_toggled(self, checked: bool) -> None:
        self.chk_log_x.setChecked(checked)

    def _reset_zoom(self) -> None:
        self.plot_widget.autoRange()

    def _on_mouse_moved(self, pos: Any) -> None:
        plot_item = self.plot_widget.getPlotItem()
        vb = plot_item.getViewBox()
        if vb.sceneBoundingRect().contains(pos):
            mouse_point = vb.mapSceneToView(pos)
            x_val = mouse_point.x()
            y_val = mouse_point.y()
            if self.chk_log_y.isChecked():
                y_val = 10**y_val
            if self.chk_log_x.isChecked():
                x_val = 10**x_val
            self.lbl_coords.setText(f"Cursor: (X: {x_val:.4g}, {'Display Y' if self.chk_waterfall.isChecked() else 'Y'}: {y_val:.4g})")

    def _current_spin_symbols(self) -> dict[str, str]:
        return {
            spin: str(controls["symbol"].currentData() or DEFAULT_SPIN_FAMILY_SYMBOLS[spin])
            for spin, controls in self.spin_style_controls.items()
        }

    def _on_axis_or_setting_changed(self) -> None:
        # Toggle wavelength input visibility on Data & Processing; keep Reduction wavelength synced
        x_key = self.combo_x.currentData()
        is_q = x_key == "Q"
        self.combo_sigma.setEnabled(True)
        self.lbl_wavelength.setVisible(is_q)
        self.spin_wavelength.setVisible(is_q)
        if hasattr(self, "spin_red_wavelength") and abs(self.spin_red_wavelength.value() - self.spin_wavelength.value()) > 1e-9:
            with QSignalBlocker(self.spin_red_wavelength):
                self.spin_red_wavelength.setValue(self.spin_wavelength.value())
        is_reference = self.combo_norm.currentData() in ("monitor_cps", "monitor_time")
        self.lbl_reference_rate.setVisible(is_reference)
        self.spin_reference_rate.setVisible(is_reference)

        symbol_mode = self.combo_symbol_mode.currentData() or "spin"
        for controls in self.spin_style_controls.values():
            controls["symbol"].setEnabled(symbol_mode == "spin")

        # Synchronize plot toolbar buttons
        self.btn_toggle_q.blockSignals(True)
        self.btn_toggle_q.setChecked(is_q)
        self._set_x_symbol("Q" if is_q else "θ")
        self.btn_toggle_q.blockSignals(False)

        self.btn_tool_log_y.blockSignals(True)
        self.btn_tool_log_y.setChecked(self.chk_log_y.isChecked())
        self.btn_tool_log_y.blockSignals(False)

        self.btn_tool_log_x.blockSignals(True)
        self.btn_tool_log_x.setChecked(self.chk_log_x.isChecked())
        self.btn_tool_log_x.blockSignals(False)

        self._update_palette_previews()
        self._update_plot()

    def _on_waterfall_changed(self, *_args) -> None:
        enabled = self.chk_waterfall.isChecked()
        self.combo_waterfall_mode.setEnabled(enabled)
        self.spin_waterfall_spacing.setEnabled(enabled)
        if enabled:
            self.chk_log_y.setChecked(self.combo_waterfall_mode.currentData() == "log")
        self._on_axis_or_setting_changed()

    def _on_shade_range_changed(self, low, high) -> None:
        self.shade_range = (low, high)
        for controls in self.spin_style_controls.values():
            controls["preview"].setRange(low, high)
        self._update_plot()

    def _update_palette_previews(self) -> None:
        for controls in self.spin_style_controls.values():
            controls["preview"].setColormap(controls["colormap"].currentText())
            controls["preview"].setTheme(self.is_dark_mode)

    def _update_data_panel_toggle(self, *_args) -> None:
        expanded = self.btn_toggle_data_panel.isChecked()
        self.bottom_tabs.setVisible(expanded)
        self.btn_toggle_data_panel.setIcon(icons.get_icon(
            "panel_bottom_close" if expanded else "panel_bottom_open", is_dark=self.is_dark_mode))
        self.btn_toggle_data_panel.setToolTip("Collapse data panel" if expanded else "Expand data panel")
        if expanded and self._data_table_dirty:
            self._flush_data_table()

    def _populate_default_legend_params(self) -> None:
        self.combo_legend_param.clear()
        for label, key in (
            ("Run number (default)", "run"),
            ("Subtitle", "subtitle"),
            ("Run # + Subtitle", "run_subtitle"),
            ("Title", "title"),
            ("Sample ID", "sample_id"),
            ("File name", "filename"),
        ):
            self.combo_legend_param.addItem(label, key)
        fit_combo_popup(self.combo_legend_param)

    def _refresh_legend_param_combo(self) -> None:
        """Populate built-in, environment-sensor, and motor legend parameter choices from loaded scans."""
        prev = self.combo_legend_param.currentData() or "run"
        self.combo_legend_param.blockSignals(True)
        try:
            self._populate_default_legend_params()
            env_keys: list[str] = sorted({
                k
                for s in self.loaded_scans.values()
                for k in (s.metadata.environment_variables or {}).keys()
            })
            # Surface temperature / field sensors near the top of the environment list
            def _env_rank(key: str) -> tuple[int, str]:
                low = key.lower()
                if "temp" in low or "lakeshore" in low:
                    return (0, low)
                if "field" in low or "mag" in low:
                    return (1, low)
                if "press" in low or "vac" in low:
                    return (2, low)
                return (3, low)

            env_keys.sort(key=_env_rank)
            leaf_counts: dict[str, int] = {}
            for k in env_keys:
                leaf = k.split("/")[-1]
                leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1
            for env_key in env_keys:
                leaf = env_key.split("/")[-1]
                short = leaf if leaf_counts[leaf] == 1 else env_key
                self.combo_legend_param.addItem(f"Env: {short}", f"env:{env_key}")

            motor_names: list[str] = sorted({
                m_name
                for s in self.loaded_scans.values()
                for m_name, m in (s.motors or {}).items()
                if m is not None and m.value is not None
            })
            for m_name in motor_names:
                unit = next(
                    (
                        s.motors[m_name].units
                        for s in self.loaded_scans.values()
                        if m_name in s.motors and s.motors[m_name].units
                    ),
                    "",
                )
                suffix = f" ({unit})" if unit else ""
                self.combo_legend_param.addItem(f"Motor: {m_name}{suffix}", f"motor:{m_name}")

            idx = self.combo_legend_param.findData(prev)
            if idx >= 0:
                self.combo_legend_param.setCurrentIndex(idx)
            else:
                self.combo_legend_param.setCurrentIndex(0)
            fit_combo_popup(self.combo_legend_param)
        finally:
            self.combo_legend_param.blockSignals(False)

    @staticmethod
    def _strip_dataset_prefix(label: str) -> str:
        text = str(label or "").strip()
        if text.startswith("[") and "]" in text:
            return text.split("]", 1)[1].strip()
        return text

    @staticmethod
    def _format_legend_scan_tag(scan: ScanData | None, param_key: str) -> str | None:
        """Format the chosen scan parameter tag for the chart legend (returns None for default 'run')."""
        if scan is None or not param_key or param_key == "run":
            return None
        meta = scan.metadata
        fallback = (
            f"#{meta.run_number}"
            if meta.run_number is not None
            else (scan.display_name or (Path(scan.file_path).name if scan.file_path else "Scan"))
        )
        if param_key == "filename":
            return scan.display_name or (Path(scan.file_path).name if scan.file_path else fallback)
        if param_key == "subtitle":
            sub = (meta.subtitle or "").strip()
            if sub:
                return sub if len(sub) <= 48 else sub[:45].rstrip() + "…"
            title = (meta.title or "").strip()
            if title:
                return title if len(title) <= 48 else title[:45].rstrip() + "…"
            return fallback
        if param_key == "run_subtitle":
            sub = (meta.subtitle or "").strip()
            if sub:
                short_sub = sub if len(sub) <= 40 else sub[:37].rstrip() + "…"
                return f"{fallback} · {short_sub}"
            return fallback
        if param_key == "title":
            title = (meta.title or "").strip()
            if title:
                return title if len(title) <= 48 else title[:45].rstrip() + "…"
            return fallback
        if param_key == "sample_id":
            sid = (meta.sample_id or "").strip()
            return sid or fallback
        if param_key.startswith("env:"):
            env_key = param_key[4:]
            val = (meta.environment_variables or {}).get(env_key)
            if val is not None and np.isfinite(val):
                leaf = env_key.split("/")[-1]
                return f"{leaf}={float(val):.4g}"
            return fallback
        if param_key.startswith("motor:"):
            m_name = param_key[6:]
            motor = (scan.motors or {}).get(m_name)
            if motor is not None and motor.value is not None:
                val = motor.value
                val_str = f"{float(val):.4g}" if isinstance(val, (int, float, np.number)) and np.isfinite(val) else str(val)
                unit = f" {motor.units}" if motor.units else ""
                return f"{m_name}={val_str}{unit}"
            return fallback
        return None

    def _format_curve_legend_name(
        self,
        curve: PlottedCurve,
        *,
        rank: int,
        spacing: float,
        offset_mode: str,
        waterfall: bool,
    ) -> str:
        """Build the display legend text for ``curve`` (always preserving the spin state)."""
        param_key = str(self.combo_legend_param.currentData() or "run")
        if param_key == "run":
            base = curve.label
        else:
            scan = self.loaded_scans.get(curve.source_path)
            tag = self._format_legend_scan_tag(scan, param_key)
            spin_text = self._strip_dataset_prefix(curve.label)
            base = f"[{tag}] {spin_text}" if tag else curve.label
        if waterfall:
            text = base + f" [offset {rank * spacing:g} {'dec' if offset_mode == 'log' else 'Y'}]"
        else:
            text = base
        return html.escape(text, quote=False)

    def _apply_chart_display(self, *_args, force: bool = False) -> None:
        self._update_data_panel_toggle()
        show_legend = self.chk_show_legend.isChecked()
        self.legend.setVisible(show_legend)
        self.spin_legend_font_size.setEnabled(show_legend)
        self.combo_legend_param.setEnabled(show_legend)
        size = self.spin_axis_font_size.value()
        legend_size = self.spin_legend_font_size.value()
        font_key = (float(size), float(legend_size), bool(self.is_dark_mode))
        if not force and font_key == self._last_axis_font_key:
            return
        self._last_axis_font_key = font_key
        font = QFont()
        font.setPointSizeF(size)
        for name in ("left", "bottom", "top", "right"):
            axis = self.plot_widget.getAxis(name)
            axis.setTickFont(font)
            axis.setLabel(axis.labelText, units=axis.labelUnits or "",
                          color="#f1f5f9" if self.is_dark_mode else "#1e293b",
                          **{"font-size": f"{size:g}pt"})
        if self.legend is not None:
            self.legend.setLabelTextSize(f"{legend_size:g}pt")
            for _sample, lbl in getattr(self.legend, "items", ()):
                lbl.setText(lbl.text)
            self.legend.updateSize()

    def _update_plot(self) -> None:
        if getattr(self, "_defer_plot", False):
            return
        self._plot_dirty = False
        self.legend.setVisible(self.chk_show_legend.isChecked())
        # Collect checked scans
        checked_scans: list[tuple[str, ScanData]] = []
        if self._has_explicit_overlay_keys:
            for k in self._overlay_keys:
                if k in self.loaded_scans:
                    checked_scans.append((k, self.loaded_scans[k]))
        else:
            for i in range(self.list_datasets.count()):
                item = self.list_datasets.item(i)
                if item.checkState() == Qt.CheckState.Checked:
                    k = item.data(Qt.ItemDataRole.UserRole)
                    if k in self.loaded_scans:
                        checked_scans.append((k, self.loaded_scans[k]))

        # Fallback only if no explicit keys/items yet, but self.scan_data is set
        if not checked_scans and not self._has_explicit_overlay_keys and self.list_datasets.count() == 0 and self.scan_data is not None:
            k = str(self.scan_data.file_path) if self.scan_data.file_path else "default"
            if k in self.loaded_scans:
                checked_scans.append((k, self.loaded_scans[k]))
            elif self.loaded_scans:
                checked_scans.append(next(iter(self.loaded_scans.items())))

        if not checked_scans:
            self.lbl_title.setText("No Datasets Selected")
            self._set_processing("No datasets selected for plotting.", [])
            self.plot_widget.clear()
            if self.plot_widget.plotItem.legend is not None:
                self.plot_widget.plotItem.legend.clear()
                self.plot_widget.plotItem.legend.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-15, 15))
            self._current_curves = []
            self._last_table_digest = None
            self._data_table_dirty = False
            self._pending_table_state = None
            self._curve_data_table.setRowCount(0)
            self._update_spin_style_visibility()
            return

        # Title header
        if len(checked_scans) == 1:
            meta = checked_scans[0][1].metadata
            scan_desc = meta.subtitle or meta.title
            title_text = f"Scan #{meta.run_number}: {scan_desc}" if meta.run_number else (scan_desc or "Scan Data")
        else:
            runs = []
            descriptions = []
            for _, s in checked_scans:
                rn = f"#{s.metadata.run_number}" if s.metadata.run_number else Path(s.file_path).name
                runs.append(rn if len(rn) <= 24 else rn[:21] + "…")
                descriptions.append(f"{rn}: {s.metadata.subtitle or s.metadata.title}")
            suffix = f" (+{len(runs)-5} more)" if len(runs) > 5 else ""
            title_text = f"Overlay: {len(runs)} scans — {', '.join(runs[:5])}{suffix}"
        self.lbl_title.setToolTip(title_text if len(checked_scans) == 1 else "\n".join(descriptions))
        self.lbl_title.setText(title_text if len(title_text) <= 160 else title_text[:157] + "…")

        x_key = self.combo_x.currentData()
        y_key = self.combo_y.currentData()
        if not x_key or not y_key:
            return

        norm_mode = self.combo_norm.currentData()
        spin_mode = self.combo_spin.currentData()
        is_multi = len(self.loaded_scans) > 1 or len(checked_scans) > 1

        all_curves: list[PlottedCurve] = []
        warnings = []
        methods = set()
        assumptions = set()
        hidden_spin_channels: list[str] = []
        excluded = 0
        x_label = x_key
        x_units = ""
        y_label = y_key
        y_units = ""
        expected_units = None
        any_reduced = any(s.is_reduced for _, s in checked_scans)
        any_raw = any(not s.is_reduced for _, s in checked_scans)
        is_mixed_reduced = any_reduced and any_raw

        def canonical_unit(unit):
            key = unit.strip()
            return {"degree": "deg", "degrees": "deg", "°": "deg",
                    "count": "counts", "cts": "counts", "sec": "s",
                    "seconds": "s", "second": "s"}.get(key.lower(), key)

        waterfall = self.chk_waterfall.isChecked()
        if waterfall:
            # In waterfall mode, spread the colormap evenly across the checked scans
            # so a checked subset of a larger folder never collapses into one shade.
            palette_order = waterfall_order([k for k, _ in checked_scans])
        else:
            palette_order = waterfall_order(list(self.loaded_scans.keys()))
        palette_count = max(1, len(palette_order))
        curve_scan_keys: dict[int, str] = {}

        for idx, (k, scan) in enumerate(checked_scans):
            name = scan.display_name or Path(scan.file_path).name
            try:
                if scan.is_reduced:
                    red_curves, cur_x_lbl, cur_x_u, cur_y_lbl, cur_y_u, red_method = self._build_reduced_curves(
                        scan,
                        x_key=x_key,
                        y_key=y_key,
                        spin_mode=spin_mode,
                        is_multi=is_multi,
                        palette_index=palette_order.index(k),
                        palette_count=palette_count,
                        warnings=warnings,
                    )
                    if scan.reduced_info and spin_mode not in ("split", "all"):
                        shown_tags = {c.spin for c in red_curves if c.spin is not None}
                        for ch_key in scan.reduced_info.channels:
                            if ch_key and ch_key not in shown_tags and ch_key not in hidden_spin_channels:
                                hidden_spin_channels.append(ch_key)
                    if red_curves:
                        x_label, x_units = cur_x_lbl, cur_x_u
                        if not any_raw:
                            y_label, y_units = cur_y_lbl, cur_y_u
                        elif not y_units:
                            y_label, y_units = cur_y_lbl, cur_y_u
                        methods.add(red_method)
                        for rc in red_curves:
                            curve_scan_keys[id(rc)] = k
                        all_curves.extend(red_curves)
                    continue

                eff_y_key = y_key
                if eff_y_key not in scan.variables:
                    if is_mixed_reduced and eff_y_key == "Reflectivity" and "ROI_Counts" in scan.variables:
                        eff_y_key = "ROI_Counts"
                        warnings.append(f"{name}: plotting ROI_Counts alongside pre-reduced Reflectivity")
                    else:
                        raise ValueError(f"missing selected Y channel {y_key}")
                y_var = scan.variables[eff_y_key]
                params = scan.reduction_params
                raw_y, bkg_counts, bkg_area_ratio, roi_notes = self._effective_roi_and_bkg_counts(scan, eff_y_key)
                for rn in roi_notes:
                    warnings.append(f"{name}: {rn}")

                th_var = scan.variables.get("th")
                th_raw = np.asarray(th_var.data, dtype=float) if th_var is not None else None
                th_corr = (th_raw - float(params.theta_offset_deg)) if th_raw is not None else None

                if x_key == "index":
                    x_data = np.arange(len(raw_y), dtype=float)
                    current_x_units = ""
                    current_x_label = "Point Index"
                elif x_key == "Q":
                    if th_var is None or th_corr is None:
                        raise ValueError("missing incident-angle channel th")
                    if canonical_unit(th_var.unit) != "deg":
                        raise ValueError("Q conversion requires th in degrees")
                    x_data = compute_q(th_corr, self.spin_wavelength.value())
                    current_x_units = "Å⁻¹"
                    current_x_label = "Q (Momentum Transfer)"
                else:
                    if x_key not in scan.variables:
                        raise ValueError(f"missing selected X channel {x_key}")
                    x_var = scan.variables[x_key]
                    x_data = np.asarray(x_var.data, dtype=float)
                    if x_key == "th" and abs(params.theta_offset_deg) > 0.0:
                        x_data = x_data - float(params.theta_offset_deg)
                    current_x_units = x_var.unit
                    current_x_label = x_var.name
                current_units = (canonical_unit(current_x_units), canonical_unit(y_var.unit))
                if expected_units is not None and current_units != expected_units:
                    raise ValueError("selected channel units differ from the other plotted scans")
                if x_data.ndim != 1 or raw_y.ndim != 1 or len(x_data) != len(raw_y):
                    raise ValueError("X and Y must be matching 1D scan channels")

                mon_var = scan.variables.get("Monitor1")
                time_var = scan.variables.get("Count", scan.variables.get("Time"))
                if norm_mode in ("monitor", "monitor_cps", "monitor_time") and mon_var is not None and not is_count_channel(mon_var.name, mon_var.unit):
                    raise ValueError("Monitor1 is not a count channel")
                if norm_mode == "time" and time_var is not None and canonical_unit(time_var.unit) != "s":
                    raise ValueError("dwell-time channel must have units of seconds")
                if norm_mode == "time" and time_var is not None and time_var.unit_source not in ("file", "unspecified"):
                    assumptions.add(f"{time_var.name} in seconds: {time_var.unit_source}")

                s1_mm, s2_mm, _ = extract_slit_widths(scan, len(raw_y))
                res_angle_unit = "Degrees" if (x_key == "th" and params.resolution_mode == "pysared") else "Qz"
                res_units = "°" if res_angle_unit == "Degrees" else "Å⁻¹"

                result = reduce_counts_pysared(
                    raw_y, norm_mode,
                    monitor=mon_var.data if mon_var is not None else None,
                    time=time_var.data if time_var is not None else None,
                    count_data=is_count_channel(y_var.name, y_var.unit),
                    variance=y_var.variance,
                    monitor_variance=mon_var.variance if mon_var is not None else None,
                    sigma_level=self.combo_sigma.currentData(),
                    reference_monitor_rate=self.spin_reference_rate.value(),
                    numerator_is_monitor=eff_y_key == "Monitor1",
                    input_units=y_var.unit,
                    theta_deg=th_raw if (th_raw is not None and len(th_raw) == len(raw_y)) else None,
                    wavelength_angstrom=self.spin_wavelength.value(),
                    s1_mm=s1_mm,
                    s2_mm=s2_mm,
                    bkg_counts=bkg_counts,
                    bkg_area_ratio=bkg_area_ratio,
                    params=params,
                    resolution_angle_unit=res_angle_unit,
                )
                for rw in (result.warnings or []):
                    warnings.append(f"{name}: {rw}")

                valid = result.valid & np.isfinite(x_data)
                unwritten_excluded = False
                wf = getattr(scan, "written_frames", None)
                if wf is not None and len(wf) == len(raw_y) and np.any(wf):
                    wf_bool = np.asarray(wf, dtype=bool)
                    if not np.all(wf_bool):
                        unwritten_excluded = bool(np.any(valid & ~wf_bool))
                        valid &= wf_bool
                f_var = scan.variables.get("Flipper1")
                f2_var = scan.variables.get("Flipper2")
                effective_spin = spin_mode
                f2_data = None
                if f_var is None:
                    if spin_mode in ("flipper0", "flipper1", "uu", "dd", "ud", "du", "nsf", "sf"):
                        raise ValueError("selected spin state requires Flipper1")
                    effective_spin = "all"
                    f_data = np.zeros(len(raw_y))
                else:
                    f_data = np.asarray(f_var.data, dtype=float)
                    if f_data.shape != raw_y.shape:
                        raise ValueError("Flipper1 length differs from the scan")
                    if f2_var is not None and len(f2_var.data) == len(raw_y):
                        f2_cand = np.asarray(f2_var.data, dtype=float)
                        if has_four_channel_flippers(f_data, f2_cand, written=wf):
                            f2_data = f2_cand
                    if spin_mode != "all":
                        valid &= np.isin(f_data, [0, 1])
                        if f2_data is not None:
                            valid &= np.isin(f2_data, [0, 1])
                dropped = len(raw_y) - int(np.count_nonzero(valid))
                excluded += dropped
                if dropped:
                    why = sorted(set(result.reasons[~result.valid]))
                    if unwritten_excluded:
                        why.append("unwritten detector frame")
                    if np.any(~np.isfinite(x_data)):
                        why.append("nonfinite X")
                    if effective_spin != "all" and np.any(~np.isin(f_data, [0, 1])):
                        why.append("invalid Flipper1 state")
                    if effective_spin != "all" and f2_data is not None and np.any(~np.isin(f2_data, [0, 1])):
                        why.append("invalid Flipper2 state")
                    warnings.append(f"{name}: {dropped} excluded ({', '.join(why)})")
                if not np.any(valid):
                    continue
                expected_units = current_units
                x_label, x_units, y_units = current_x_label, current_x_units, result.units
                methods.add(result.method)
                original_indices = np.flatnonzero(valid)
                curves = split_by_flipper(
                    x_data[valid], result.values[valid],
                    result.sigma[valid] if result.sigma is not None else None,
                    f_data[valid], spin_mode=effective_spin,
                    palette_index=palette_order.index(k),
                    dataset_count=palette_count,
                    down_colormap=self.combo_down_colormap.currentText(),
                    up_colormap=self.combo_up_colormap.currentText(),
                    ud_colormap=self.combo_ud_colormap.currentText(),
                    du_colormap=self.combo_du_colormap.currentText(),
                    nr_colormap=self.combo_nr_colormap.currentText(),
                    shade_range=self.shade_range,
                    dark=self.is_dark_mode,
                    dataset_name=f"#{scan.metadata.run_number}" if is_multi and scan.metadata.run_number else (name if is_multi else ""),
                    flipper2_data=f2_data[valid] if f2_data is not None else None,
                    symbol_mode=str(self.combo_symbol_mode.currentData() or "spin"),
                    spin_symbols=self._current_spin_symbols(),
                )
                if f_var is not None and effective_spin not in ("split", "all"):
                    shown_spins = {c.spin for c in curves if c.spin is not None}
                    all_avail = split_indices_by_flipper(
                        x_data[valid],
                        f_data[valid],
                        spin_mode="split",
                        flipper2_data=f2_data[valid] if f2_data is not None else None,
                    )
                    for spin_key, _lbl, _idx in all_avail:
                        if spin_key and spin_key not in shown_spins and spin_key not in hidden_spin_channels:
                            hidden_spin_channels.append(spin_key)
                for curve in curves:
                    source_indices = original_indices[curve.indices]
                    # Apply per-curve left/right point trimming & remove-zeros filter (pySAred 1.5.3)
                    keep = trim_curve_mask(
                        len(curve.x), curve.y,
                        skip_left=params.skip_left,
                        skip_right=params.skip_right,
                        remove_zeros=params.remove_zeros,
                    )
                    if not np.any(keep):
                        continue
                    source_indices = source_indices[keep]
                    curve.x = curve.x[keep]
                    curve.y = curve.y[keep]
                    curve.y_err = curve.y_err[keep] if curve.y_err is not None else None
                    curve.y_lower = result.lower[source_indices] if result.lower is not None else None
                    curve.y_upper = result.upper[source_indices] if result.upper is not None else None
                    curve.indices = source_indices
                    curve.uncertainty_method = result.method
                    curve.source_path = scan.file_path
                    curve.normalization = norm_mode
                    curve.reference_monitor_rate = (
                        self.spin_reference_rate.value() if norm_mode in ("monitor_cps", "monitor_time") else None
                    )
                    curve.x_units, curve.y_units = x_units, y_units
                    curve.wavelength = self.spin_wavelength.value() if x_key == "Q" else None
                    curve.resolution = result.resolution[source_indices] if result.resolution is not None else None
                    curve.resolution_units = res_units if curve.resolution is not None else ""
                    curve.overill_coeff = result.overill_coeff[source_indices] if result.overill_coeff is not None else None
                    curve.theta_deg = th_corr[source_indices] if th_corr is not None else None
                    curve.theta_offset_deg = float(params.theta_offset_deg)
                    curve.reduction_summary = params.summary()
                    curve.show_overillumination_curve = bool(params.show_overillumination_curve)
                    curve_scan_keys[id(curve)] = k
                    all_curves.append(curve)
            except ValueError as error:
                warnings.append(f"{name}: skipped — {error}")

        self._current_curves = all_curves
        ref_formula = f"(N / Monitor1) × {self.spin_reference_rate.value():g} monitor counts/s (fixed reference)"
        formulas = {
            "raw": "Y",
            "monitor": "N / Monitor1",
            "time": "N / dwell time",
            "monitor_cps": ref_formula,
            "monitor_time": ref_formula,
        }
        if any_reduced and not any_raw:
            status = (
                f"Pre-reduced pySAred reflectivity (plotted as-is): "
                f"{'; '.join(sorted(methods)) or 'no compatible data'}; {excluded} invalid points excluded."
            )
            red_lams = sorted({
                c.wavelength for c in all_curves
                if c.is_reduced and c.wavelength is not None
            })
            if x_key == "Q" and red_lams:
                lam_str = ", ".join(f"{w:g} Å" for w in red_lams)
                status += f" Wavelength: {lam_str}."
            for _, s in checked_scans:
                if s.is_reduced and s.reduced_info and s.reduced_info.angle_mode_source.startswith("default"):
                    assumptions.add(f"{s.display_name or Path(s.file_path).name}: {s.reduced_info.angle_mode_source}")
        else:
            status = f"Processing (pySAred 1.5.3): {formulas.get(norm_mode, norm_mode)}; {'; '.join(sorted(methods)) or 'no compatible data'}; {excluded} invalid points excluded."
            if is_mixed_reduced:
                status += " Pre-reduced pySAred scans plotted as-is."
            if x_key == "Q":
                status += f" Wavelength: {self.spin_wavelength.value():g} Å."
        notes = []  # shown under the title; the method description is not repeated there
        hidden = sum(np.count_nonzero((c.x <= 0) if self.chk_log_x.isChecked() else np.zeros(len(c.x), dtype=bool))
                     + np.count_nonzero((c.y <= 0) if self.chk_log_y.isChecked() else np.zeros(len(c.y), dtype=bool)) for c in all_curves)
        if hidden:
            notes.append(f"Log axes hide nonpositive coordinates ({hidden} coordinate values); retained in table/export.")
        if hidden_spin_channels:
            notes.append(
                f"Polarization filter active ({self.combo_spin.currentText()}): "
                f"hiding {', '.join(hidden_spin_channels)}."
            )
        if self.chk_log_y.isChecked() and any(c.y_lower is not None and np.any(c.y_lower <= 0) for c in all_curves):
            notes.append("Nonpositive lower bounds cannot be drawn on a log axis; use linear view/table.")
        self._processing_warnings = warnings
        if assumptions:
            notes.append("Unit assumptions: " + "; ".join(sorted(assumptions)) + ".")
        if warnings:
            notes.append(" | ".join(warnings))
        if notes:
            status += " " + " ".join(notes)
        offset_mode = self.combo_waterfall_mode.currentData()
        spacing = self.spin_waterfall_spacing.value()
        visible_keys = {curve_scan_keys.get(id(c), c.source_path) for c in all_curves}
        ordered_keys = waterfall_order([key for key in self.loaded_scans.keys() if key in visible_keys])
        ranks = {key: rank for rank, key in enumerate(ordered_keys)}
        if waterfall and ordered_keys and len(ordered_keys) != len(palette_order):
            n_vis = len(ordered_keys)
            family_to_pal_key = {"u": "up", "d": "down", "ud": "ud", "du": "du", "nr": "nr"}
            for curve in all_curves:
                ck = curve_scan_keys.get(id(curve), curve.source_path)
                pal = spin_palette(
                    ranks.get(ck, 0),
                    n_vis,
                    down=self.combo_down_colormap.currentText(),
                    up=self.combo_up_colormap.currentText(),
                    ud=self.combo_ud_colormap.currentText(),
                    du=self.combo_du_colormap.currentText(),
                    nr=self.combo_nr_colormap.currentText(),
                    shade_range=self.shade_range,
                    dark=self.is_dark_mode,
                )
                fam = spin_style_family(curve.spin)
                curve.color = pal[family_to_pal_key.get(fam, "nr")]
        if waterfall:
            units = "decades" if offset_mode == "log" else "Y units"
            status += f" Waterfall display: {spacing:g} {units} per scan, ascending scan number then unnumbered load order; spins share offsets. Table/export values are unshifted."
        self._set_processing(status, notes)

        # Clear existing items
        self.plot_widget.clear()
        if self.plot_widget.plotItem.legend is not None:
            self.plot_widget.plotItem.legend.clear()
            self.plot_widget.plotItem.legend.setLabelTextSize(f"{self.spin_legend_font_size.value():g}pt")
            self.plot_widget.plotItem.legend.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-15, 15))

        # Labels (apply current axis font size in one pass instead of twice per redraw)
        text_color = "#f1f5f9" if self.is_dark_mode else "#1e293b"
        axis_font_pt = self.spin_axis_font_size.value()
        lbl_style = {"font-size": f"{axis_font_pt:g}pt"}
        self.plot_widget.setLabel("bottom", x_label, units=x_units, color=text_color, **lbl_style)
        self.plot_widget.setLabel(
            "left",
            y_label + (" (waterfall display)" if waterfall else ""),
            units=y_units,
            color=text_color,
            **lbl_style,
        )

        bot_ax = self.plot_widget.getPlotItem().getAxis("bottom")
        if bot_ax is not None:
            bot_ax.enableAutoSIPrefix(False)
            bot_ax.setSIPrefixEnableRanges(())
            bot_ax.autoSIPrefixScale = 1.0
            bot_ax.labelUnitPrefix = ""
            bot_ax._updateLabel()

        log_x = self.chk_log_x.isChecked()
        log_y = self.chk_log_y.isChecked()
        self.plot_widget.setLogMode(x=log_x, y=log_y)

        style = self.combo_style.currentData()
        show_errors = self.chk_errors.isChecked()

        # Render curves
        ovl_drawn: set[str] = set()
        for curve in all_curves:
            px = curve.x
            ck = curve_scan_keys.get(id(curve), curve.source_path)
            rank = ranks.get(ck, 0) if waterfall else 0
            py = display_values(curve.y, rank, spacing, offset_mode) if waterfall else curve.y
            lower_display = display_values(curve.y_lower, rank, spacing, offset_mode) if waterfall else curve.y_lower
            upper_display = display_values(curve.y_upper, rank, spacing, offset_mode) if waterfall else curve.y_upper
            perr = curve.y_err

            if waterfall and np.any(np.isfinite(curve.y) & ~np.isfinite(py)) and OVERFLOW_NOTE not in notes:
                notes.append(OVERFLOW_NOTE)
                self._set_processing(self.processing_status + " " + OVERFLOW_NOTE, notes)
            valid = np.isfinite(px) & np.isfinite(py)
            if log_x:
                valid &= (px > 0)
            if log_y:
                valid &= (py > 0)

            if not np.any(valid):
                continue

            cx = px[valid]
            cy = py[valid]
            cerr = perr[valid] if perr is not None else None

            controls = self.spin_style_controls.get(spin_style_family(curve.spin))
            line_width = controls["line_width"].value() if controls else 2
            marker_size = controls["marker_size"].value() if controls else 5
            dashed = controls is not None and controls["line_style"].currentData() == "dashed"
            pen = pg.mkPen(curve.color, width=line_width,
                           style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine) if style in ("both", "line") else None
            symbol = curve.symbol if style in ("both", "points") and marker_size > 0 else None
            brush = curve.color if symbol is not None else None

            self.plot_widget.plot(
                cx,
                cy,
                pen=pen,
                symbol=symbol,
                symbolSize=marker_size,
                symbolPen=pg.mkPen(curve.color, width=1),
                symbolBrush=brush,
                name=self._format_curve_legend_name(
                    curve, rank=rank, spacing=spacing, offset_mode=offset_mode, waterfall=waterfall
                ),
            )

            # Optional footprint factor c0 overlay (once per scan, matching pySAred "Show Overillumination")
            if (curve.show_overillumination_curve and curve.overill_coeff is not None
                    and ck not in ovl_drawn):
                ovl_y = curve.overill_coeff
                ovl_ok = np.isfinite(px) & np.isfinite(ovl_y) & (ovl_y > 0)
                if log_x:
                    ovl_ok &= (px > 0)
                if np.any(ovl_ok):
                    param_key = str(self.combo_legend_param.currentData() or "run")
                    ovl_tag = (
                        self._format_legend_scan_tag(self.loaded_scans.get(ck), param_key)
                        if param_key != "run"
                        else None
                    )
                    if ovl_tag:
                        prefix = f"[{ovl_tag}] "
                    else:
                        prefix = f"[{curve.dataset_name}] " if curve.dataset_name else ""
                    ovl_color = semantic_colors(self.is_dark_mode)["overillumination"]
                    self.plot_widget.plot(
                        px[ovl_ok],
                        ovl_y[ovl_ok],
                        pen=pg.mkPen(ovl_color, width=1.6, style=Qt.PenStyle.DashLine),
                        name=html.escape(f"{prefix}Overillumination c₀", quote=False),
                    )
                    ovl_drawn.add(ck)

            if show_errors and curve.y_lower is not None and len(cx) > 0:
                lower = lower_display[valid]
                upper = upper_display[valid]
                x_pts = np.log10(cx) if log_x else cx
                if log_y:
                    y_pts = np.log10(cy)
                    top_err, bot_err = log_error_bounds(cy, lower, upper)
                else:
                    y_pts = cy
                    top_err, bot_err = upper - cy, cy - lower
                self.plot_widget.addItem(pg.ErrorBarItem(
                    x=x_pts, y=y_pts, top=top_err, bottom=bot_err,
                    beam=0, pen=pg.mkPen(curve.color, width=line_width),
                ))

        self._apply_chart_display()
        self._update_spin_style_visibility()

        # Update spreadsheet (skipped when display-only controls changed; deferred while panel is collapsed)
        self._axis_labels = (x_label, y_label)
        self._schedule_data_table_update(all_curves, x_label, y_label)

    @staticmethod
    def _table_content_digest(curves: list[PlottedCurve], x_label: str, y_label: str) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(x_label.encode("utf-8"))
        h.update(b"\x00")
        h.update(y_label.encode("utf-8"))
        for c in curves:
            h.update(b"\x01")
            h.update((c.dataset_name or "Default").encode("utf-8"))
            h.update(b"\x00")
            h.update(c.label.encode("utf-8"))
            h.update(b"\x00")
            h.update(c.uncertainty_method.encode("utf-8"))
            h.update(b"\x00")
            h.update((c.resolution_units or "").encode("utf-8"))
            for arr in (c.indices, c.x, c.y, c.y_err, c.y_lower, c.y_upper, c.resolution):
                h.update(b"\x02")
                if arr is not None:
                    h.update(np.ascontiguousarray(arr).tobytes())
        return h.digest()

    def _schedule_data_table_update(self, curves: list[PlottedCurve], x_label: str, y_label: str) -> None:
        digest = self._table_content_digest(curves, x_label, y_label)
        if digest == self._last_table_digest and not self._data_table_dirty:
            return
        self._pending_table_state = (list(curves), x_label, y_label, digest)
        if not self.btn_toggle_data_panel.isChecked():
            self._data_table_dirty = True
            return
        self._flush_data_table()

    def _flush_data_table(self) -> None:
        state = self._pending_table_state
        self._data_table_dirty = False
        if state is None:
            return
        curves, x_label, y_label, digest = state
        if digest == self._last_table_digest:
            return
        self._last_table_digest = digest
        self._update_data_table(curves, x_label, y_label)

    def _update_data_table(self, curves: list[PlottedCurve], x_label: str, y_label: str) -> None:
        total_rows = sum(len(c.x) for c in curves)
        has_res = any(c.resolution is not None for c in curves)
        res_units = next((c.resolution_units for c in curves if c.resolution is not None and c.resolution_units), "")
        res_hdr = f"Resolution σ ({res_units})" if res_units else "Resolution σ"
        headers = [
            "Dataset", "State / Curve", "Step Index", x_label, y_label,
            "Std uncertainty", "Lower bound", "Upper bound", "Uncertainty method",
        ]
        if has_res:
            headers.append(res_hdr)

        table = self._curve_data_table
        table.setUpdatesEnabled(False)
        table.blockSignals(True)
        try:
            table.setRowCount(total_rows)
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            hdr = table.horizontalHeader()
            hdr.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            hdr.setStretchLastSection(False)
            hdr.setMinimumSectionSize(64)

            fm = table.fontMetrics()
            col_widths = [fm.horizontalAdvance(h) + 28 for h in headers]
            cur_row = 0
            for c in curves:
                ds_name = c.dataset_name or "Default"
                n_pts = len(c.x)
                y_err = c.y_err
                y_lo = c.y_lower
                y_hi = c.y_upper
                res = c.resolution
                indices = c.indices
                x_arr = c.x
                y_arr = c.y
                n_idx = len(indices)
                n_err = len(y_err) if y_err is not None else 0
                n_res = len(res) if res is not None else 0
                # Sample up to 8 rows per curve for fast column-width estimation instead of O(N*cols) layout scan.
                sample_step = max(1, n_pts // 8)
                for i in range(n_pts):
                    orig_idx = str(indices[i] if i < n_idx else i)
                    x_txt = f"{x_arr[i]:.6g}"
                    y_txt = f"{y_arr[i]:.6g}"
                    err_txt = f"{y_err[i]:.4g}" if (y_err is not None and i < n_err) else "--"
                    lo_txt = f"{y_lo[i]:.6g}" if y_lo is not None else "--"
                    hi_txt = f"{y_hi[i]:.6g}" if y_hi is not None else "--"
                    table.setItem(cur_row, 0, QTableWidgetItem(ds_name))
                    table.setItem(cur_row, 1, QTableWidgetItem(c.label))
                    table.setItem(cur_row, 2, QTableWidgetItem(orig_idx))
                    table.setItem(cur_row, 3, QTableWidgetItem(x_txt))
                    table.setItem(cur_row, 4, QTableWidgetItem(y_txt))
                    table.setItem(cur_row, 5, QTableWidgetItem(err_txt))
                    table.setItem(cur_row, 6, QTableWidgetItem(lo_txt))
                    table.setItem(cur_row, 7, QTableWidgetItem(hi_txt))
                    table.setItem(cur_row, 8, QTableWidgetItem(c.uncertainty_method))
                    if has_res:
                        r_txt = (
                            f"{res[i]:.4g}"
                            if (res is not None and i < n_res and np.isfinite(res[i]))
                            else "--"
                        )
                        table.setItem(cur_row, 9, QTableWidgetItem(r_txt))
                    if i % sample_step == 0 or i == n_pts - 1:
                        vals = (ds_name, c.label, orig_idx, x_txt, y_txt, err_txt, lo_txt, hi_txt, c.uncertainty_method)
                        for col_i, txt in enumerate(vals):
                            w_px = fm.horizontalAdvance(txt) + 24
                            if w_px > col_widths[col_i]:
                                col_widths[col_i] = w_px
                        if has_res:
                            w_px = fm.horizontalAdvance(r_txt) + 24
                            if w_px > col_widths[9]:
                                col_widths[9] = w_px
                    cur_row += 1

            for col, width in enumerate(col_widths):
                table.setColumnWidth(col, min(max(width, 72), 280))
        finally:
            table.blockSignals(False)
            table.setUpdatesEnabled(True)

    def _set_processing(self, status: str, notes: list[str]) -> None:
        self.processing_status = status
        self.lbl_processing.setText(" ".join(notes))
        self.lbl_processing.setVisible(bool(notes))

    def _build_reduced_curves(
        self,
        scan: ScanData,
        *,
        x_key: str,
        y_key: str,
        spin_mode: str,
        is_multi: bool,
        palette_index: int,
        palette_count: int | None = None,
        warnings: list[str],
    ) -> tuple[list[PlottedCurve], str, str, str, str, str]:
        """Build PlottedCurve list for a pre-reduced pySAred scan without double-reducing it."""
        info = scan.reduced_info
        name = scan.display_name or Path(scan.file_path).name
        if info is None or not info.channels:
            raise ValueError("reduced scan contains no channel data")

        if y_key == "ROI_Counts":
            eff_y = "Reflectivity"
            warnings.append(f"{name}: pre-reduced pySAred reflectivity plotted as-is alongside ROI_Counts")
        elif y_key in ("Reflectivity", "Resolution", "Qz", "th"):
            eff_y = y_key
        else:
            raise ValueError(f"missing selected Y channel {y_key}")

        selected_keys = select_reduced_channels(list(info.channels.keys()), spin_mode)
        if not selected_keys:
            return [], x_key, "", eff_y, "", ""

        sigma_level = float(self.combo_sigma.currentData() or 1)
        eff_lam = float(info.wavelength) if (info.wavelength is not None and info.wavelength > 0) else float(self.spin_wavelength.value())
        pal = spin_palette(
            palette_index,
            palette_count if palette_count is not None else len(self.loaded_scans),
            down=self.combo_down_colormap.currentText(),
            up=self.combo_up_colormap.currentText(),
            ud=self.combo_ud_colormap.currentText(),
            du=self.combo_du_colormap.currentText(),
            nr=self.combo_nr_colormap.currentText(),
            dark=self.is_dark_mode,
            shade_range=self.shade_range,
        )
        symbol_mode = str(self.combo_symbol_mode.currentData() or "spin")
        spin_symbols = self._current_spin_symbols()
        color_map = {
            "uu": pal["uu"],
            "dd": pal["dd"],
            "ud": pal["ud"],
            "du": pal["du"],
            None: pal["nr"],
        }
        dataset_name = (
            f"#{scan.metadata.run_number}"
            if (is_multi and scan.metadata.run_number)
            else (name if is_multi else "")
        )
        prefix = f"[{dataset_name}] " if dataset_name else ""
        res_units_map = {"Qz": "Å⁻¹", "Degrees": "°", "Radians": "rad"}

        curves: list[PlottedCurve] = []
        x_label, x_units = x_key, ""
        y_label, y_units = eff_y, ""
        method = f"pySAred reduced uncertainty (1σ; displayed at {sigma_level:g}σ)"

        for ch_key in selected_keys:
            ch = info.channels[ch_key]
            # Derive Qz and th preserving the native coordinate exactly
            if ch.angle_mode == "Qz":
                qz_arr = np.asarray(ch.angle, dtype=float)
                arg = qz_arr * eff_lam / (4.0 * np.pi)
                ok_sin = np.isfinite(arg) & (np.abs(arg) <= 1.0)
                th_arr = np.full_like(qz_arr, np.nan)
                th_arr[ok_sin] = np.degrees(np.arcsin(arg[ok_sin]))
            elif ch.angle_mode == "Degrees":
                th_arr = np.asarray(ch.angle, dtype=float)
                qz_arr = compute_q(th_arr, eff_lam)
            else:  # Radians
                th_arr = np.degrees(np.asarray(ch.angle, dtype=float))
                qz_arr = compute_q(th_arr, eff_lam)

            if x_key in ("Q", "Qz"):
                x_arr = qz_arr
                x_label = "Q (Momentum Transfer)"
                x_units = "Å⁻¹"
            elif x_key == "th":
                x_arr = th_arr
                x_label = "th"
                x_units = "deg"
            elif x_key == "index":
                x_arr = np.arange(len(ch.intensity), dtype=float)
                x_label = "Point Index"
                x_units = ""
            elif x_key == "Resolution":
                if ch.resolution is None:
                    raise ValueError("selected X channel Resolution is absent in this 3-column .dat file")
                x_arr = np.asarray(ch.resolution, dtype=float)
                x_label = "Resolution"
                x_units = res_units_map.get(ch.angle_mode, "")
            elif x_key == "Reflectivity":
                x_arr = np.asarray(ch.intensity, dtype=float)
                x_label = "Reflectivity"
                x_units = ""
            else:
                raise ValueError(f"missing selected X channel {x_key}")

            if eff_y == "Reflectivity":
                y_arr = np.asarray(ch.intensity, dtype=float)
                y_err = np.asarray(ch.uncertainty, dtype=float)
                y_lower = y_arr - sigma_level * y_err
                y_upper = y_arr + sigma_level * y_err
                y_label = "Reflectivity"
                y_units = ""
            elif eff_y == "Resolution":
                if ch.resolution is None:
                    warnings.append(f"{name} ({ch.channel or 'NR'}): no resolution column in .dat file")
                    continue
                y_arr = np.asarray(ch.resolution, dtype=float)
                y_err = None
                y_lower = None
                y_upper = None
                y_label = "Resolution σ"
                y_units = res_units_map.get(ch.angle_mode, "")
                method = "pre-reduced resolution column (no uncertainty)"
            elif eff_y == "Qz":
                y_arr = qz_arr
                y_err = y_lower = y_upper = None
                y_label = "Qz"
                y_units = "Å⁻¹"
                method = "pre-reduced coordinate"
            else:  # th
                y_arr = th_arr
                y_err = y_lower = y_upper = None
                y_label = "th"
                y_units = "deg"
                method = "pre-reduced coordinate"

            valid = np.isfinite(x_arr) & np.isfinite(y_arr)
            if y_err is not None:
                valid &= np.isfinite(y_err)
            if not np.any(valid):
                continue

            idx_arr = np.flatnonzero(valid)
            order = np.argsort(x_arr[idx_arr])
            idx_arr = idx_arr[order]
            ch_label = ch.channel if ch.channel else "Reduced"
            res_arr = ch.resolution[idx_arr] if ch.resolution is not None else None
            red_desc = (
                f"pre-reduced pySAred ({info.mode}, {info.angle_mode}"
                + (f", λ={info.wavelength:g} Å" if info.wavelength else "")
                + ")"
            )
            ch_symbol = resolve_curve_symbol(
                ch.channel,
                palette_index,
                symbol_mode=symbol_mode,
                spin_symbols=spin_symbols,
            )
            curves.append(
                PlottedCurve(
                    label=f"{prefix}{ch_label}",
                    spin=ch.channel,
                    x=x_arr[idx_arr],
                    y=y_arr[idx_arr],
                    y_err=y_err[idx_arr] if y_err is not None else None,
                    y_lower=y_lower[idx_arr] if y_lower is not None else None,
                    y_upper=y_upper[idx_arr] if y_upper is not None else None,
                    color=color_map.get(ch.channel, pal["all"]),
                    indices=idx_arr,
                    dataset_name=dataset_name,
                    uncertainty_method=method,
                    source_path=scan.file_path,
                    normalization="reduced",
                    reference_monitor_rate=None,
                    x_units=x_units,
                    y_units=y_units,
                    wavelength=eff_lam,
                    symbol=ch_symbol,
                    resolution=res_arr,
                    resolution_units=res_units_map.get(ch.angle_mode, "") if res_arr is not None else "",
                    theta_deg=th_arr[idx_arr],
                    native_qz=qz_arr[idx_arr],
                    reduction_summary=red_desc,
                    is_reduced=True,
                )
            )

        return curves, x_label, x_units, y_label, y_units, method

    def _source_paths(self) -> list[str]:
        paths: list[str] = []
        for scan in self.loaded_scans.values():
            for p in scan.all_source_paths():
                if p not in paths:
                    paths.append(p)
        return paths

    def _default_export_name(self, kind: str, suffix: str):
        def name() -> str:
            stems = sorted({Path(c.source_path).stem for c in self._current_curves if c.source_path})
            stem = stems[0] if len(stems) == 1 else ("overlay" if stems else "scan")
            return f"{stem}_{kind}{suffix}"
        return name

    def _default_pysared_dat_name(self) -> str:
        sources = list(dict.fromkeys(c.source_path for c in self._current_curves if c.source_path))
        if len(sources) == 1:
            scan = self.loaded_scans.get(sources[0])
            if scan is not None and scan.is_reduced and scan.reduced_info is not None:
                return f"{scan.reduced_info.base_name}_export.dat"
            return f"{Path(sources[0]).stem}.dat"
        return "overlay.dat" if sources else "reduced.dat"

    def has_export_data(self) -> bool:
        return bool(self._current_curves)

    def export_image(self) -> Path | None:
        """Save the chart (axes and visible legend) as PNG or SVG."""
        if not self._current_curves:
            QMessageBox.information(self, "No Data", "No curves currently plotted to export.")
            return None
        return export_plot_image(self, self.plot_widget.plotItem, self._default_export_name("reflectivity", ".png")(),
                                 self._source_paths(), "Export Reflectivity Plot Image")

    def export_data(self) -> Path | None:
        """Save the plotted curves (unshifted values, intervals, processing) as tab-delimited text."""
        if not self._current_curves:
            QMessageBox.information(self, "No Data", "No curves currently plotted to export.")
            return None
        try:
            target = ask_output_path(self, "Export Reflectivity Data (tab-delimited)",
                                     self._default_export_name("reflectivity", ".txt")(), TABLE_FILTERS,
                                     self._source_paths())
            if target is None:
                return None
            header, columns, rows = reflectivity_table(
                self._current_curves, *getattr(self, "_axis_labels", ("X", "Y")), self.processing_status,
                getattr(self, "_processing_warnings", []))
            count = write_table(target, header, columns, rows, self._source_paths())
        except Exception as error:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Export Failed", f"Failed to save data:\n{error}")
            return None
        QMessageBox.information(self, "Export Succeeded", f"Exported {count} data points to {target.name}.")
        return target

    def prepare_pysared_curves(
        self,
        curves: list[PlottedCurve],
        *,
        angle_mode: str = "Qz",
        include_resolution: bool | None = None,
    ) -> list[PlottedCurve]:
        """Clone ``curves`` and recompute per-scan resolution in ``angle_mode`` for pySAred ``.dat`` export."""
        from copy import copy as shallow_copy
        from pySAview.core.reduction.overillumination import compute_overillumination_series
        from pySAview.core.reduction.resolution import compute_resolution_pysared

        export_curves: list[PlottedCurve] = []
        lam = self.spin_wavelength.value()
        for curve in curves:
            c = shallow_copy(curve)
            scan = self.loaded_scans.get(curve.source_path)
            if scan is not None and not scan.is_reduced:
                p = scan.reduction_params
                want_res = bool(p.include_resolution) if include_resolution is None else bool(include_resolution)
                if want_res and c.theta_deg is not None:
                    th_var = scan.variables.get("th")
                    n_full = len(th_var.data) if th_var is not None else len(next(iter(scan.variables.values())).data)
                    s1_full, s2_full, _ = extract_slit_widths(scan, n_full)
                    if s1_full is not None and s2_full is not None:
                        s1_c = s1_full[c.indices]
                        s2_c = s2_full[c.indices]
                        if p.overillumination:
                            _, fp_c, _ = compute_overillumination_series(
                                s1_c, s2_c, c.theta_deg,
                                sample_length_mm=p.sample_length_mm,
                                distance_s1_mm=p.distance_s1_mm,
                                distance_s2_mm=p.distance_s2_mm,
                            )
                        else:
                            fp_c = s2_c
                        c.resolution = compute_resolution_pysared(
                            c.theta_deg, s1_c, s2_c, fp_c,
                            wavelength_angstrom=lam,
                            wavelength_resolution=p.wavelength_resolution,
                            distance_s1_mm=p.distance_s1_mm,
                            distance_s2_mm=p.distance_s2_mm,
                            mode=p.resolution_mode,
                            angle_unit=angle_mode,
                        )
                elif not want_res:
                    c.resolution = None
            elif scan is not None and scan.is_reduced and scan.reduced_info is not None:
                if include_resolution is False or scan.reduced_info.angle_mode != angle_mode:
                    c.resolution = None
            export_curves.append(c)
        return export_curves

    def export_pysared_dat(self) -> list[tuple[Path, int]] | None:
        """Save plotted curves as pySAred / pySAred_EH ``.dat`` file(s) and companion summary ``.txt``."""
        if not self._current_curves:
            QMessageBox.information(self, "No Data", "No curves currently plotted to export.")
            return None
        angle_mode = self.combo_dat_angle.currentData() or "Qz"
        source_paths = self._source_paths()
        try:
            target = ask_output_path(
                self,
                "Export pySAred Reflectivity (.dat)",
                self._default_pysared_dat_name(),
                "pySAred Data Files (*.dat);;All Files (*.*)",
                source_paths,
            )
            if target is None:
                return None
            lam = self.spin_wavelength.value()
            export_curves = self.prepare_pysared_curves(self._current_curves, angle_mode=angle_mode)

            scan_records: list[dict] = []
            written = write_pysared_dat(
                target,
                export_curves,
                angle_mode=angle_mode,
                include_resolution=True,
                remove_zeros=False,
                wavelength=lam,
                source_paths=source_paths,
                scan_records=scan_records,
            )

            summary_files: list[Path] = []
            norm_mode = self.combo_norm.currentData() or "raw"
            for rec in scan_records:
                scan = self.loaded_scans.get(rec["source_path"])
                rec_lam = (
                    float(scan.reduced_info.wavelength)
                    if (scan is not None and scan.is_reduced and scan.reduced_info and scan.reduced_info.wavelength)
                    else lam
                )
                sum_target = rec["directory"] / f"{rec['scan_stem']}_SFM_Data_reduction_summary.txt"
                sum_path = write_pysared_summary(
                    sum_target,
                    input_file=rec["source_path"] or str(target),
                    output_files=rec["output_files"],
                    components=rec["components"],
                    angle_mode=angle_mode,
                    wavelength=rec_lam,
                    scan=scan,
                    norm_mode=norm_mode,
                    source_paths=source_paths,
                )
                summary_files.append(sum_path)
        except Exception as error:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Export Failed", f"Failed to save pySAred .dat file:\n{error}")
            return None
        all_names = [p.name for p, _ in written] + [s.name for s in summary_files]
        total_pts = sum(cnt for _, cnt in written)
        QMessageBox.information(
            self, "Export Succeeded", f"Exported {total_pts} points to {', '.join(all_names)}."
        )
        return written

    def get_session_state(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot of ScanPlotView axes, processing, and chart display settings."""
        spin_styles: dict[str, dict[str, Any]] = {}
        for spin, controls in self.spin_style_controls.items():
            spin_styles[spin] = {
                "colormap": str(controls["colormap"].currentText()),
                "symbol": str(controls["symbol"].currentData() or DEFAULT_SPIN_FAMILY_SYMBOLS[spin]),
                "line_style": str(controls["line_style"].currentData() or "solid"),
                "line_width": float(controls["line_width"].value()),
                "marker_size": float(controls["marker_size"].value()),
            }
        return {
            "x_axis": self.combo_x.currentData(),
            "y_axis": self.combo_y.currentData(),
            "normalization": str(self.combo_norm.currentData() or "raw"),
            "reference_rate": float(self.spin_reference_rate.value()),
            "sigma": int(self.combo_sigma.currentData() or 1),
            "wavelength": float(self.spin_wavelength.value()),
            "spin_filter": str(self.combo_spin.currentData() or "split"),
            "plot_style": str(self.combo_style.currentData() or "both"),
            "log_x": bool(self.chk_log_x.isChecked()),
            "log_y": bool(self.chk_log_y.isChecked()),
            "show_errors": bool(self.chk_errors.isChecked()),
            "show_legend": bool(self.chk_show_legend.isChecked()),
            "legend_font_size": float(self.spin_legend_font_size.value()),
            "legend_param": str(self.combo_legend_param.currentData() or "run"),
            "show_data_panel": bool(self.chk_show_data_panel.isChecked()),
            "axis_font_size": float(self.spin_axis_font_size.value()),
            "waterfall_enabled": bool(self.chk_waterfall.isChecked()),
            "waterfall_mode": str(self.combo_waterfall_mode.currentData() or "log"),
            "waterfall_spacing": float(self.spin_waterfall_spacing.value()),
            "shade_range": [float(self.shade_range[0]), float(self.shade_range[1])],
            "symbol_mode": str(self.combo_symbol_mode.currentData() or "spin"),
            "channel_style_filter": self._spin_style_filter_mode,
            "spin_styles": spin_styles,
        }

    def apply_session_state(self, state: dict[str, Any]) -> None:
        """Restore ScanPlotView axes, processing, and chart display settings from a session dict."""
        if not isinstance(state, dict):
            return

        widgets_to_block: list[QWidget] = [
            self.combo_x,
            self.combo_y,
            self.combo_norm,
            self.spin_reference_rate,
            self.combo_sigma,
            self.spin_wavelength,
            self.spin_red_wavelength,
            self.combo_spin,
            self.combo_style,
            self.chk_log_x,
            self.chk_log_y,
            self.chk_errors,
            self.chk_show_legend,
            self.spin_legend_font_size,
            self.combo_legend_param,
            self.chk_show_data_panel,
            self.spin_axis_font_size,
            self.chk_waterfall,
            self.combo_waterfall_mode,
            self.spin_waterfall_spacing,
            self.combo_symbol_mode,
        ]
        for controls in self.spin_style_controls.values():
            widgets_to_block.extend([
                controls["colormap"],
                controls["symbol"],
                controls["line_style"],
                controls["line_width"],
                controls["marker_size"],
            ])

        blockers = [QSignalBlocker(w) for w in widgets_to_block]
        try:
            def _set_combo_data(combo: QComboBox, val: Any) -> None:
                if val is None:
                    return
                idx = combo.findData(val)
                if idx < 0 and isinstance(val, str):
                    idx = combo.findText(val)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

            def _set_spin(spin: QDoubleSpinBox | QSpinBox, val: Any) -> None:
                if type(val) in (int, float) and math.isfinite(val):
                    if spin.minimum() <= val <= spin.maximum():
                        spin.setValue(int(round(val)) if isinstance(spin, QSpinBox) else float(val))

            _set_combo_data(self.combo_x, state.get("x_axis"))
            _set_combo_data(self.combo_y, state.get("y_axis"))
            norm_val = state.get("normalization")
            if norm_val == "monitor_time":
                norm_val = "monitor_cps"
            _set_combo_data(self.combo_norm, norm_val)
            _set_spin(self.spin_reference_rate, state.get("reference_rate"))
            if type(state.get("sigma")) in (int, float) and math.isfinite(state["sigma"]):
                _set_combo_data(self.combo_sigma, int(round(state["sigma"])))
            _set_spin(self.spin_wavelength, state.get("wavelength"))
            _set_spin(self.spin_red_wavelength, self.spin_wavelength.value())
            _set_combo_data(self.combo_spin, state.get("spin_filter"))
            _set_combo_data(self.combo_style, state.get("plot_style"))

            if type(state.get("log_x")) is bool:
                self.chk_log_x.setChecked(state["log_x"])
            if type(state.get("log_y")) is bool:
                self.chk_log_y.setChecked(state["log_y"])
            if type(state.get("show_errors")) is bool:
                self.chk_errors.setChecked(state["show_errors"])
            if type(state.get("show_legend")) is bool:
                self.chk_show_legend.setChecked(state["show_legend"])
            _set_spin(self.spin_legend_font_size, state.get("legend_font_size"))
            self._refresh_legend_param_combo()
            legend_param_val = state.get("legend_param")
            if legend_param_val is None or self.combo_legend_param.findData(legend_param_val) < 0:
                _set_combo_data(self.combo_legend_param, "run")
            else:
                _set_combo_data(self.combo_legend_param, legend_param_val)
            if type(state.get("show_data_panel")) is bool:
                self.chk_show_data_panel.setChecked(state["show_data_panel"])

            _set_spin(self.spin_axis_font_size, state.get("axis_font_size"))

            if type(state.get("waterfall_enabled")) is bool:
                self.chk_waterfall.setChecked(state["waterfall_enabled"])
            _set_combo_data(self.combo_waterfall_mode, state.get("waterfall_mode"))
            _set_spin(self.spin_waterfall_spacing, state.get("waterfall_spacing"))

            shades = state.get("shade_range")
            if (
                isinstance(shades, (list, tuple))
                and len(shades) == 2
                and all(type(v) in (int, float) and math.isfinite(v) for v in shades)
                and 0.0 <= float(shades[0]) <= float(shades[1]) <= 1.0
            ):
                self.shade_range = (float(shades[0]), float(shades[1]))
                for controls in self.spin_style_controls.values():
                    controls["preview"].setRange(*self.shade_range)

            _set_combo_data(self.combo_symbol_mode, state.get("symbol_mode"))

            ch_filter = state.get("channel_style_filter")
            if not (isinstance(ch_filter, str) and ch_filter in self.spin_style_filter_buttons):
                ch_filter = "auto"
            self._spin_style_filter_mode = ch_filter
            btn = self.spin_style_filter_buttons[ch_filter]
            with QSignalBlocker(btn):
                btn.setChecked(True)

            spin_styles = state.get("spin_styles")
            if isinstance(spin_styles, dict):
                for spin, cfg in spin_styles.items():
                    controls = self.spin_style_controls.get(spin)
                    if controls is None or not isinstance(cfg, dict):
                        continue
                    cmap = cfg.get("colormap")
                    if isinstance(cmap, str):
                        idx = controls["colormap"].findText(cmap)
                        if idx >= 0:
                            controls["colormap"].setCurrentIndex(idx)
                    _set_combo_data(controls["symbol"], cfg.get("symbol"))
                    _set_combo_data(controls["line_style"], cfg.get("line_style"))
                    _set_spin(controls["line_width"], cfg.get("line_width"))
                    _set_spin(controls["marker_size"], cfg.get("marker_size"))
        finally:
            del blockers

        wf_on = self.chk_waterfall.isChecked()
        self.combo_waterfall_mode.setEnabled(wf_on)
        self.spin_waterfall_spacing.setEnabled(wf_on)
        self.bottom_tabs.setVisible(self.chk_show_data_panel.isChecked())
        self._on_axis_or_setting_changed()
