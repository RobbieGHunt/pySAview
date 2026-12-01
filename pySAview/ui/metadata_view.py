"""Metadata and instrument motors dashboard for SuperADAM scans."""

from __future__ import annotations

import html
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.models import MotorInfo, ScanData
from pySAview.core.reduction.polarization import describe_scan_polarization


class MetadataView(QWidget):
    """Scan experiment metadata and motor positioners inspection dashboard."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scan_data: ScanData | None = None
        self._all_motors: dict[str, MotorInfo] = {}
        self._init_ui()

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(True)
        splitter.setMinimumSize(0, 0)
        splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        # ---------------- Top Cards: Experiment & Sample ----------------
        top_widget = QWidget()
        top_widget.setMinimumSize(0, 0)
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)

        # Card 1: Experiment Details
        grp_exp = QGroupBox("Experiment & Scan Details")
        grp_exp.setMinimumSize(0, 0)
        exp_layout = QVBoxLayout(grp_exp)
        exp_layout.setSpacing(6)
        self.lbl_exp_details = QLabel("No file loaded.")
        self.lbl_exp_details.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.lbl_exp_details.setWordWrap(True)
        self.lbl_exp_details.setMinimumWidth(0)
        self.lbl_exp_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        exp_layout.addWidget(self.lbl_exp_details)
        top_layout.addWidget(grp_exp, 1)

        # Card 2: Sample & Environment
        self.grp_sample = QGroupBox("Sample & Environment")
        self.grp_sample.setMinimumSize(0, 0)
        sample_layout = QVBoxLayout(self.grp_sample)
        sample_layout.setSpacing(6)
        self.lbl_sample_details = QLabel("No sample metadata available.")
        self.lbl_sample_details.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.lbl_sample_details.setWordWrap(True)
        self.lbl_sample_details.setMinimumWidth(0)
        self.lbl_sample_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sample_layout.addWidget(self.lbl_sample_details)
        top_layout.addWidget(self.grp_sample, 1)

        top_scroll = QScrollArea()
        top_scroll.setWidgetResizable(True)
        top_scroll.setFrameShape(QFrame.Shape.NoFrame)
        top_scroll.setMinimumSize(0, 0)
        top_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        top_scroll.setWidget(top_widget)
        splitter.addWidget(top_scroll)

        # ---------------- Bottom: Motor Positions Table ----------------
        bottom_widget = QWidget()
        bottom_widget.setMinimumSize(0, 0)
        bottom_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)

        header_row = QHBoxLayout()
        self.lbl_motors_header = QLabel("<b>SUPERADAM Motors & Positioners:</b>")
        self.lbl_motors_header.setMinimumWidth(0)
        self.lbl_motors_header.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header_row.addWidget(self.lbl_motors_header, 1)

        self.filter_motor = QLineEdit()
        self.filter_motor.setAccessibleName("Filter motors or parameters by name")
        self.filter_motor.setMinimumWidth(0)
        self.filter_motor.setPlaceholderText("Filter motors by name… (Ctrl+F)")
        self.filter_motor.setClearButtonEnabled(True)
        self.filter_motor.textChanged.connect(self._filter_motors)
        self.lbl_motors_header.setBuddy(self.filter_motor)
        header_row.addWidget(self.filter_motor, 1)
        bottom_layout.addLayout(header_row)

        self.table_motors = QTableWidget(0, 5)
        self.table_motors.setAccessibleName("Instrument motors and scan parameters")
        self.table_motors.setMinimumSize(0, 0)
        self.table_motors.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_motors.setAlternatingRowColors(True)
        self.table_motors.setHorizontalHeaderLabels([
            "Motor Name", "Current Value", "Target Value", "Offset Value", "Units"
        ])
        self.table_motors.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_motors.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        bottom_layout.addWidget(self.table_motors, 1)

        splitter.addWidget(bottom_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([220, 500])

        main_layout.addWidget(splitter, 1)

        self.shortcut_find = QShortcut(QKeySequence.StandardKey.Find, self)
        self.shortcut_find.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut_find.activated.connect(self.focus_search)

    def focus_search(self) -> None:
        """Focus and select the motor/parameter search box (Ctrl+F)."""
        self.filter_motor.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.filter_motor.selectAll()

    def set_data(self, scan_data: ScanData | None) -> None:
        """Assign scan data and render metadata cards and motor / reduction parameter table."""
        self.scan_data = scan_data
        esc = html.escape

        if (
            scan_data is None
            or (
                not scan_data.file_path
                and not scan_data.variables
                and not scan_data.motors
                and not scan_data.is_reduced
            )
        ):
            self._all_motors = {}
            self.grp_sample.setTitle("Sample & Environment")
            self.lbl_exp_details.setText("No file loaded.")
            self.lbl_sample_details.setText("No sample metadata available.")
            self.lbl_motors_header.setText("<b>SUPERADAM Motors & Positioners:</b>")
            self.filter_motor.setPlaceholderText("Filter motors by name...")
            self.table_motors.setRowCount(0)
            return

        meta = scan_data.metadata

        if scan_data.is_reduced and scan_data.reduced_info is not None:
            info = scan_data.reduced_info
            summary = info.summary
            self.grp_sample.setTitle("pySAred Reduction Summary")
            ch_names = [esc(c.channel or "unpolarized") for c in info.channels.values()]
            exp_lines = [
                f"<b>Run Number:</b> #{esc(str(meta.run_number)) if meta.run_number is not None else 'N/A'}",
                f"<b>Base Name:</b> {esc(info.base_name)}",
                f"<b>Format / Mode:</b> {esc(meta.mode or info.mode)}",
                f"<b>Loaded Channels:</b> {', '.join(ch_names) or 'N/A'}",
                f"<b>Angle Coordinate:</b> {esc(info.angle_mode)} ({esc(info.angle_mode_source)})",
                f"<b>Wavelength:</b> {info.wavelength:g} Å" if info.wavelength else "<b>Wavelength:</b> N/A (using chart λ)",
                f"<b>Generated:</b> {esc(meta.start_time or 'N/A')}",
                f"<b>Source Input File:</b> {esc(summary.input_file if summary and summary.input_file else 'N/A')}",
            ]
            self.lbl_exp_details.setText("<br>".join(exp_lines))

            sample_lines = []
            if summary is not None:
                if summary.corrections:
                    sample_lines.append("<b>Applied Reduction Corrections:</b>")
                    for k, v in summary.corrections.items():
                        sample_lines.append(f"  • {esc(k)}: {esc(v or '(empty)')}")
                if summary.roi_settings:
                    sample_lines.append("<b>ROI Settings:</b>")
                    for k, v in summary.roi_settings.items():
                        sample_lines.append(f"  • {esc(k)}: {esc(v)}")
                if summary.slit_values:
                    sample_lines.append("<b>Slit Values:</b>")
                    for k, v in summary.slit_values.items():
                        sample_lines.append(f"  • {esc(k)}: {esc(v)}")
            if not sample_lines:
                sample_lines = ["No companion pySAred reduction summary file found."]
            self.lbl_sample_details.setText("<br>".join(sample_lines))

            self.lbl_motors_header.setText("<b>pySAred Reduction Parameters & Channel Details:</b>")
            self.filter_motor.setPlaceholderText("Filter parameters by name...")
            self._populate_reduced_table(scan_data)
            self._filter_motors(self.filter_motor.text())
            return

        self.grp_sample.setTitle("Sample & Environment")
        self.lbl_motors_header.setText("<b>SUPERADAM Motors & Positioners:</b>")
        self.filter_motor.setPlaceholderText("Filter motors by name...")
        self.table_motors.setColumnCount(5)
        self.table_motors.setHorizontalHeaderLabels([
            "Motor Name", "Current Value", "Target Value", "Offset Value", "Units"
        ])
        self.table_motors.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_motors.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        # Format experiment card
        mode_str = esc(meta.mode) if meta.mode else "N/A"
        preset_str = f" (Preset: {meta.preset:g})" if meta.preset is not None else ""
        exp_lines = [
            f"<b>Run Number:</b> #{esc(str(meta.run_number)) if meta.run_number is not None else 'N/A'}",
            f"<b>Title:</b> {esc(meta.title or 'N/A')}",
        ]
        if meta.subtitle:
            exp_lines.append(f"<b>Subtitle:</b> {esc(meta.subtitle)}")
        exp_lines.extend([
            f"<b>Proposal:</b> {esc(meta.proposal or 'N/A')}",
            f"<b>User:</b> {esc(meta.user or 'N/A')} (Local Contact: {esc(meta.local_contact or 'N/A')})",
            f"<b>Start Time:</b> {esc(meta.start_time or 'N/A')}",
            f"<b>End Time:</b> {esc(meta.end_time or 'N/A')}",
            f"<b>Duration:</b> {meta.duration:.1f} s" if meta.duration is not None else "<b>Duration:</b> N/A",
            f"<b>Mode:</b> {mode_str}{preset_str}",
            f"<b>Polarization:</b> {esc(describe_scan_polarization(scan_data))}",
            f"<b>Reactor Power:</b> {meta.reactor_power:.2f} kW" if meta.reactor_power is not None else "<b>Reactor Power:</b> N/A",
        ])
        self.lbl_exp_details.setText("<br>".join(exp_lines))

        # Format sample & environment card
        mass_str = f"{esc(meta.sample_mass)} g" if meta.sample_mass else "N/A"
        area_str = f"{esc(meta.surface_area)} mm²" if meta.surface_area else "N/A"
        sample_lines = [
            f"<b>Sample ID:</b> {esc(meta.sample_id or 'N/A')}",
            f"<b>Formula:</b> {esc(meta.chemical_formula or 'N/A')}",
            f"<b>Consistence:</b> {esc(meta.sample_consistance or 'N/A')}",
            f"<b>Mass / Area:</b> {mass_str} / {area_str}",
        ]
        if meta.sample_size:
            sample_lines.append(f"<b>Sample Size:</b> {esc(meta.sample_size)}")
        if meta.environment_variables:
            sample_lines.append("<b>Environment Sensors:</b>")
            for k, val in meta.environment_variables.items():
                sensor_name = esc(k.split("/")[-1])
                sample_lines.append(f"  • {sensor_name}: {val:.4g}")
        self.lbl_sample_details.setText("<br>".join(sample_lines))

        # Motor table
        self._all_motors = scan_data.motors
        self._populate_motor_table(self._all_motors)
        self._filter_motors(self.filter_motor.text())

    def _populate_reduced_table(self, scan_data: ScanData) -> None:
        info = scan_data.reduced_info
        rows: list[tuple[str, str, str]] = []
        if info is not None:
            for ch_key, ch in info.channels.items():
                ch_lbl = ch.channel or "unpolarized"
                n_cols = 4 if ch.resolution is not None else 3
                rows.append((
                    f"Channel {ch_lbl}",
                    f"{len(ch.intensity)} pts ({n_cols} cols, {ch.angle_mode})",
                    Path(ch.source_path).name,
                ))
            summary = info.summary
            if summary is not None:
                if summary.unpack_mode:
                    rows.append(("Nomad unpacking mode", summary.unpack_mode, "Summary"))
                if summary.component_order:
                    rows.append(("Component order", ", ".join(summary.component_order), "Summary"))
                if summary.monitor_source:
                    rows.append(("Monitor source", summary.monitor_source, "Summary"))
                for label, val, unit in (
                    ("Wavelength", summary.wavelength, "Å"),
                    ("Wavelength resolution", summary.wavelength_resolution, "Δλ/λ"),
                    ("Distance S1-sample", summary.distance_s1_mm, "mm"),
                    ("Distance S2-sample", summary.distance_s2_mm, "mm"),
                    ("Distance sample-detector", summary.distance_sample_detector_mm, "mm"),
                    ("Full angular offset", summary.theta_offset_deg, "deg"),
                ):
                    if val is not None:
                        rows.append((label, f"{val:g}", unit))
                for k, v in summary.corrections.items():
                    rows.append((k, v or "--", "Correction"))
                for k, v in summary.roi_settings.items():
                    rows.append((k, v, "ROI"))
                for k, v in summary.slit_values.items():
                    rows.append((f"Slit {k}", v, "Slits"))
                for comp, stats in summary.component_stats.items():
                    for sk, sv in stats.items():
                        rows.append((f"{comp}: {sk}", sv, "Points"))

        self.table_motors.setColumnCount(3)
        self.table_motors.setHorizontalHeaderLabels(["Parameter", "Value", "Section / File"])
        self.table_motors.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table_motors.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_motors.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table_motors.setRowCount(len(rows))
        for r, (param, val, sec) in enumerate(rows):
            self.table_motors.setItem(r, 0, QTableWidgetItem(param))
            self.table_motors.setItem(r, 1, QTableWidgetItem(val))
            self.table_motors.setItem(r, 2, QTableWidgetItem(sec))

    def _populate_motor_table(self, motors: dict[str, MotorInfo]) -> None:
        self.table_motors.setRowCount(len(motors))
        for row, (name, m) in enumerate(sorted(motors.items())):
            self.table_motors.setItem(row, 0, QTableWidgetItem(name))

            val_str = f"{m.value:.5g}" if isinstance(m.value, (int, float)) else str(m.value or "--")
            tgt_str = f"{m.target_value:.5g}" if isinstance(m.target_value, (int, float)) else str(m.target_value or "--")
            off_str = f"{m.offset_value:.5g}" if isinstance(m.offset_value, (int, float)) else str(m.offset_value or "--")

            self.table_motors.setItem(row, 1, QTableWidgetItem(val_str))
            self.table_motors.setItem(row, 2, QTableWidgetItem(tgt_str))
            self.table_motors.setItem(row, 3, QTableWidgetItem(off_str))
            self.table_motors.setItem(row, 4, QTableWidgetItem(m.units or ""))

    def _filter_motors(self, text: str) -> None:
        query = text.strip().lower()
        if not query:
            for r in range(self.table_motors.rowCount()):
                self.table_motors.setRowHidden(r, False)
            return

        for r in range(self.table_motors.rowCount()):
            item = self.table_motors.item(r, 0)
            matches = query in item.text().lower() if item else False
            self.table_motors.setRowHidden(r, not matches)
