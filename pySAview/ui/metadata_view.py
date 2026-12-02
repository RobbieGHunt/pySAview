"""Metadata and instrument motors dashboard for SuperADAM scans."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import html
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.export_tables import write_table
from pySAview.core.metadata_comparison import (
    ComparisonRow,
    ComparisonTable,
    build_metadata_comparison,
)
from pySAview.core.models import MotorInfo, ScanData
from pySAview.core.reduction.polarization import describe_scan_polarization
from pySAview.ui import icons
from pySAview.ui.plot_tools import ask_output_path
from pySAview.ui.theme import set_semantic_role


class MetadataView(QWidget):
    """Scan experiment metadata, motor positioners, and multi-scan comparison dashboard."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scan_data: ScanData | None = None
        self._all_motors: dict[str, MotorInfo] = {}
        self._loaded_scans: dict[str, ScanData] = {}
        self._checked_keys: list[str] = []
        self._comparison: ComparisonTable = ComparisonTable((), (), ())
        self.is_dark_mode: bool = False
        self.session_source_paths: Callable[[], Iterable[str]] | None = None
        self._init_ui()
        self.set_theme(False)

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # ---------------- Mode Toggle Header ----------------
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(6)

        self.btn_mode_active = QPushButton("Active Scan")
        self.btn_mode_active.setCheckable(True)
        self.btn_mode_active.setChecked(True)
        self.btn_mode_active.setAccessibleName("Show active scan metadata and motors")
        self.btn_mode_active.setToolTip("Inspect experiment details, sample metadata, and motors for the active scan.")

        self.btn_mode_compare = QPushButton("Compare Scans")
        self.btn_mode_compare.setCheckable(True)
        self.btn_mode_compare.setAccessibleName("Compare metadata and motors across loaded scans")
        self.btn_mode_compare.setToolTip("Compare polarization, environment sensors, slits, and motors across multiple scans.")

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_mode_active, 0)
        self.mode_group.addButton(self.btn_mode_compare, 1)
        self.btn_mode_active.clicked.connect(lambda: self.set_view_mode("active"))
        self.btn_mode_compare.clicked.connect(lambda: self.set_view_mode("compare"))

        mode_row.addWidget(self.btn_mode_active)
        mode_row.addWidget(self.btn_mode_compare)
        mode_row.addStretch(1)
        main_layout.addLayout(mode_row)

        self.mode_stack = QStackedWidget()
        self.mode_stack.setMinimumSize(0, 0)
        self.mode_stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        main_layout.addWidget(self.mode_stack, 1)

        # ================ Page 0: Active Scan View ================
        active_page = QWidget()
        active_page.setMinimumSize(0, 0)
        active_layout = QVBoxLayout(active_page)
        active_layout.setContentsMargins(0, 0, 0, 0)
        active_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(True)
        splitter.setMinimumSize(0, 0)
        splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        # Top Cards: Experiment & Sample
        top_widget = QWidget()
        top_widget.setMinimumSize(0, 0)
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)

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

        # Bottom: Motor Positions Table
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
        active_layout.addWidget(splitter, 1)
        self.mode_stack.addWidget(active_page)

        # ================ Page 1: Multi-Scan Comparison View ================
        compare_page = QWidget()
        compare_page.setMinimumSize(0, 0)
        compare_layout = QVBoxLayout(compare_page)
        compare_layout.setContentsMargins(0, 0, 0, 0)
        compare_layout.setSpacing(6)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(8)

        lbl_scope = QLabel("Scope:")
        self.combo_compare_scope = QComboBox()
        self.combo_compare_scope.addItem("Checked scans", "checked")
        self.combo_compare_scope.addItem("All loaded scans", "all")
        self.combo_compare_scope.setAccessibleName("Comparison scan scope")
        self.combo_compare_scope.setToolTip("Compare only scans checked in Loaded Scans, or every loaded scan.")
        lbl_scope.setBuddy(self.combo_compare_scope)
        self.combo_compare_scope.currentIndexChanged.connect(self._rebuild_comparison)
        ctrl_row.addWidget(lbl_scope)
        ctrl_row.addWidget(self.combo_compare_scope)

        self.filter_compare = QLineEdit()
        self.filter_compare.setAccessibleName("Filter comparison parameters or motors")
        self.filter_compare.setMinimumWidth(0)
        self.filter_compare.setPlaceholderText("Filter parameters or motors… (Ctrl+F)")
        self.filter_compare.setClearButtonEnabled(True)
        self.filter_compare.textChanged.connect(self._apply_compare_filters)
        ctrl_row.addWidget(self.filter_compare, 1)

        self.chk_diff_only = QCheckBox("Differences only")
        self.chk_diff_only.setAccessibleName("Show only rows that differ across scans")
        self.chk_diff_only.setToolTip("Hide parameters that have identical values across all compared scans.")
        self.chk_diff_only.toggled.connect(self._apply_compare_filters)
        ctrl_row.addWidget(self.chk_diff_only)

        self.btn_copy_compare = QPushButton("Copy TSV")
        self.btn_copy_compare.setAccessibleName("Copy comparison table as tab-separated text")
        self.btn_copy_compare.setToolTip("Copy visible comparison rows to the clipboard as tab-separated text.")
        self.btn_copy_compare.clicked.connect(self.copy_comparison_tsv)
        ctrl_row.addWidget(self.btn_copy_compare)

        self.btn_export_compare = QPushButton("Export TSV…")
        self.btn_export_compare.setAccessibleName("Export comparison table to tab-delimited file")
        self.btn_export_compare.setToolTip("Save visible comparison rows to a tab-delimited .txt file.")
        self.btn_export_compare.clicked.connect(self.export_comparison_tsv)
        ctrl_row.addWidget(self.btn_export_compare)

        compare_layout.addLayout(ctrl_row)

        self.lbl_compare_status = QLabel("Load scans to compare metadata and motors.")
        self.lbl_compare_status.setWordWrap(True)
        self.lbl_compare_status.setMinimumWidth(0)
        compare_layout.addWidget(self.lbl_compare_status)

        self.table_compare = QTableWidget(0, 2)
        self.table_compare.setAccessibleName("Multi-scan metadata and motor comparison table")
        self.table_compare.setMinimumSize(0, 0)
        self.table_compare.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_compare.setAlternatingRowColors(False)
        self.table_compare.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table_compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table_compare.horizontalHeader().setStretchLastSection(False)
        self.table_compare.setHorizontalHeaderLabels(["Category", "Parameter"])
        compare_layout.addWidget(self.table_compare, 1)

        self.mode_stack.addWidget(compare_page)

        self.shortcut_find = QShortcut(QKeySequence.StandardKey.Find, self)
        self.shortcut_find.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut_find.activated.connect(self.focus_search)

    def _apply_mode_button_styles(self) -> None:
        if self.is_dark_mode:
            style = (
                "QPushButton {"
                " background-color: #1e293b;"
                " color: #cbd5e1;"
                " border: 1px solid #475569;"
                " border-radius: 5px;"
                " padding: 4px 12px;"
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
                " border: 1px solid #cbd5e1;"
                " border-radius: 5px;"
                " padding: 4px 12px;"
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
                "}"
                "QPushButton:disabled {"
                " background-color: #f1f5f9;"
                " color: #64748b;"
                " border-color: #e2e8f0;"
                "}"
            )
        for btn in (self.btn_mode_active, self.btn_mode_compare):
            btn.setStyleSheet(style)

    def set_theme(self, is_dark: bool) -> None:
        """Update icons, mode toggle buttons, and comparison diff highlight tint."""
        self.is_dark_mode = bool(is_dark)
        self._apply_mode_button_styles()
        set_semantic_role(self.lbl_compare_status, "muted", is_dark=self.is_dark_mode)
        self.btn_copy_compare.setIcon(icons.get_icon("copy", is_dark=self.is_dark_mode, size=16))
        self.btn_export_compare.setIcon(icons.get_icon("download", is_dark=self.is_dark_mode, size=16))
        self._restyle_compare_rows()

    def set_view_mode(self, mode: str) -> None:
        """Switch between ``'active'`` single-scan view and ``'compare'`` multi-scan table."""
        is_compare = mode == "compare"
        self.btn_mode_active.setChecked(not is_compare)
        self.btn_mode_compare.setChecked(is_compare)
        self.mode_stack.setCurrentIndex(1 if is_compare else 0)
        if is_compare:
            self._rebuild_comparison()

    def set_loaded_scans(
        self,
        loaded_scans: Mapping[str, ScanData],
        checked_keys: Sequence[str] | None = None,
    ) -> None:
        """Update the workspace scan catalog used by Compare Scans."""
        self._loaded_scans = dict(loaded_scans)
        self._checked_keys = list(checked_keys) if checked_keys is not None else list(self._loaded_scans.keys())
        n_loaded = len(self._loaded_scans)
        self.btn_mode_compare.setText(f"Compare Scans ({n_loaded})" if n_loaded else "Compare Scans")
        self.btn_mode_compare.setEnabled(n_loaded >= 1)
        if n_loaded == 0 and self.mode_stack.currentIndex() == 1:
            self.set_view_mode("active")
        if self.mode_stack.currentIndex() == 1 or n_loaded == 0:
            self._rebuild_comparison()

    def _selected_compare_scans(self) -> list[ScanData]:
        scope = self.combo_compare_scope.currentData() or "checked"
        if scope == "checked":
            scans = [self._loaded_scans[k] for k in self._checked_keys if k in self._loaded_scans]
            if scans:
                return scans
        return list(self._loaded_scans.values())

    def _diff_row_brush(self) -> QBrush:
        # Subtle high-contrast tint so text remains comfortably >= 4.5:1 in both Light and Dark themes
        return QBrush(QColor("#2c2510" if self.is_dark_mode else "#fef9c3"))

    def _rebuild_comparison(self) -> None:
        scans = self._selected_compare_scans()
        self._comparison = build_metadata_comparison(scans)
        table = self.table_compare
        table.setUpdatesEnabled(False)
        try:
            headers = ["Category", "Parameter", *self._comparison.scan_headers]
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            table.setRowCount(len(self._comparison.rows))
            diff_brush = self._diff_row_brush()
            for r_idx, row in enumerate(self._comparison.rows):
                cells = (row.category, row.parameter, *row.values)
                for c_idx, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    if c_idx == 1 and row.differs:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    if row.differs:
                        item.setBackground(diff_brush)
                    table.setItem(r_idx, c_idx, item)
            table.resizeColumnsToContents()
            for c_idx in range(table.columnCount()):
                width = table.columnWidth(c_idx)
                table.setColumnWidth(c_idx, min(max(width + 16, 84), 260))
        finally:
            table.setUpdatesEnabled(True)
        self._apply_compare_filters()

    def _restyle_compare_rows(self) -> None:
        diff_brush = self._diff_row_brush()
        clear_brush = QBrush()
        table = self.table_compare
        for r_idx, row in enumerate(self._comparison.rows):
            if r_idx >= table.rowCount():
                break
            brush = diff_brush if row.differs else clear_brush
            for c_idx in range(table.columnCount()):
                item = table.item(r_idx, c_idx)
                if item is not None:
                    item.setBackground(brush)

    def _visible_comparison_rows(self) -> list[ComparisonRow]:
        rows: list[ComparisonRow] = []
        for r_idx, row in enumerate(self._comparison.rows):
            if r_idx < self.table_compare.rowCount() and not self.table_compare.isRowHidden(r_idx):
                rows.append(row)
        return rows

    def _apply_compare_filters(self) -> None:
        query = self.filter_compare.text().strip().lower()
        diff_only = self.chk_diff_only.isChecked()
        visible_count = 0
        diff_count = 0
        for r_idx, row in enumerate(self._comparison.rows):
            if row.differs:
                diff_count += 1
            matches_diff = (not diff_only) or row.differs
            matches_text = (
                not query
                or query in row.category.lower()
                or query in row.parameter.lower()
                or any(query in v.lower() for v in row.values)
            )
            show = matches_diff and matches_text
            self.table_compare.setRowHidden(r_idx, not show)
            if show:
                visible_count += 1

        n_scans = len(self._comparison.scan_headers)
        has_rows = visible_count > 0 and n_scans > 0
        self.btn_copy_compare.setEnabled(has_rows)
        self.btn_export_compare.setEnabled(has_rows)
        if n_scans == 0:
            self.lbl_compare_status.setText("Load scans to compare metadata and motors.")
        else:
            scope_note = ""
            if (self.combo_compare_scope.currentData() == "checked") and not [
                k for k in self._checked_keys if k in self._loaded_scans
            ]:
                scope_note = " (no scans checked — showing all loaded)"
            self.lbl_compare_status.setText(
                f"Comparing {n_scans} scan(s){scope_note}: showing {visible_count} of {len(self._comparison.rows)} "
                f"parameters ({diff_count} differing)."
            )

    def _source_paths(self) -> list[str]:
        if self.session_source_paths is not None:
            return list(self.session_source_paths())
        return [p for p in self._comparison.scan_paths if p]

    def copy_comparison_tsv(self) -> bool:
        """Copy visible comparison rows to the clipboard as tab-separated text."""
        visible = self._visible_comparison_rows()
        if not visible or not self._comparison.scan_headers:
            return False
        text = self._comparison.to_tsv_text(visible)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.lbl_compare_status.setText(f"Copied {len(visible)} comparison rows ({len(self._comparison.scan_headers)} scans) to clipboard.")
        return True

    def export_comparison_tsv(self) -> Path | None:
        """Export visible comparison rows to a guarded tab-delimited text file."""
        visible = self._visible_comparison_rows()
        if not visible or not self._comparison.scan_headers:
            QMessageBox.information(self, "No Data", "No comparison rows available to export.")
            return None
        try:
            target = ask_output_path(
                self,
                "Export Metadata Comparison",
                "metadata_comparison.txt",
                "Tab-delimited Text (*.txt *.tsv);;All Files (*.*)",
                self._source_paths(),
            )
            if target is None:
                return None
            header, columns, rows = self._comparison.to_tsv_parts(visible)
            count = write_table(target, header, columns, rows, self._source_paths())
        except Exception as error:  # noqa: BLE001
            QMessageBox.critical(self, "Export Failed", f"Failed to export comparison:\n{error}")
            return None
        QMessageBox.information(self, "Export Succeeded", f"Exported {count} comparison rows to {target.name}.")
        return target

    def focus_search(self) -> None:
        """Focus and select the active search box (Ctrl+F)."""
        target = self.filter_compare if self.mode_stack.currentIndex() == 1 else self.filter_motor
        target.setFocus(Qt.FocusReason.ShortcutFocusReason)
        target.selectAll()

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
            name = item.text().lower() if item else ""
            self.table_motors.setRowHidden(r, query not in name)
