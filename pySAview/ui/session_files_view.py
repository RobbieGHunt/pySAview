"""Global session files panel for managing loaded NeXus scans and chart overlays."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.models import ScanData
from pySAview.core.reduction.polarization import detect_scan_polarization_mode
from pySAview.ui import icons
from pySAview.ui.flow_layout import FlowLayout
from pySAview.ui.theme import semantic_colors, set_semantic_role


class SessionFilesView(QWidget):
    """Global sidebar listing all loaded NeXus and reduced scans in pySAview."""

    active_file_changed = pyqtSignal(str)          # Emits file_path when clicked/selected
    overlay_selection_changed = pyqtSignal(list)   # Emits list[str] of checked file_paths for plot overlay
    open_requested = pyqtSignal()
    add_requested = pyqtSignal()                   # Backward-compatible alias (Open now appends)
    unload_requested = pyqtSignal()
    close_requested = pyqtSignal()                 # Backward-compatible alias for unload_requested
    set_import_folder_requested = pyqtSignal()
    refresh_import_folder_requested = pyqtSignal()
    clear_import_folder_requested = pyqtSignal()
    minimized_changed = pyqtSignal(bool)           # Emits True when minimized, False when expanded

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_dark_mode: bool = False
        self.is_minimized: bool = False
        self._last_expanded_width: int = 280
        self._scans: dict[str, ScanData] = {}
        self._active_key: str | None = None
        self._import_folder: Path | None = None

        self._init_ui()
        # Keep legacy close_requested listeners synchronized when unload_requested fires.
        self.unload_requested.connect(self.close_requested.emit)

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ---------------- 1. Expanded State Container ----------------
        self.expanded_container = QWidget()
        self.expanded_container.setMinimumSize(0, 0)
        self.expanded_container.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        exp_outer = QVBoxLayout(self.expanded_container)
        exp_outer.setContentsMargins(0, 0, 0, 0)
        exp_outer.setSpacing(0)

        exp_scroll = QScrollArea()
        exp_scroll.setWidgetResizable(True)
        exp_scroll.setFrameShape(QFrame.Shape.NoFrame)
        exp_scroll.setMinimumSize(0, 0)
        exp_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        exp_inner = QWidget()
        exp_inner.setMinimumSize(0, 0)
        exp_layout = QVBoxLayout(exp_inner)
        exp_layout.setContentsMargins(8, 8, 8, 8)
        exp_layout.setSpacing(8)

        # 1. Header with file count and minimize button
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        self.lbl_header = QLabel("Loaded Scans (0)")
        self.lbl_header.setMinimumWidth(0)
        self.lbl_header.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_header, "section-title", is_dark=self.is_dark_mode)
        header_row.addWidget(self.lbl_header, 1)

        self.btn_minimize = QPushButton()
        self.btn_minimize.setIcon(icons.get_icon("panel_left_close", is_dark=self.is_dark_mode))
        self.btn_minimize.setToolTip("Minimize Sidebar to left (Ctrl+B)")
        self.btn_minimize.setAccessibleName("Minimize loaded scans sidebar")
        self.btn_minimize.setFixedSize(28, 26)
        self.btn_minimize.clicked.connect(self.toggle_minimized)
        header_row.addWidget(self.btn_minimize)

        exp_layout.addLayout(header_row)

        # 2. File actions row: Open File(s)… (appends by default) and Unload
        act_row = FlowLayout(margin=0, h_spacing=4, v_spacing=4)

        self.btn_open = QPushButton("Open File(s)…")
        self.btn_open.setToolTip("Open and add scan file(s) to the current session (Ctrl+O)")
        self.btn_open.clicked.connect(self.open_requested.emit)
        act_row.addWidget(self.btn_open)

        self.btn_unload = QPushButton("Unload")
        self.btn_unload.setToolTip("Unload currently active scan from session (Ctrl+W or Delete)")
        self.btn_unload.clicked.connect(self.unload_requested.emit)
        act_row.addWidget(self.btn_unload)
        # Backward-compatible alias for older code/tests referencing the former "close" button name.
        self.btn_close = self.btn_unload

        exp_layout.addLayout(act_row)

        # 2b. Import Folder watch & incremental refresh controls
        self.import_folder_frame = QFrame()
        self.import_folder_frame.setObjectName("importFolderFrame")
        self.import_folder_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.import_folder_frame.setMinimumSize(0, 0)
        folder_layout = QVBoxLayout(self.import_folder_frame)
        folder_layout.setContentsMargins(6, 5, 6, 5)
        folder_layout.setSpacing(4)

        folder_hdr = QHBoxLayout()
        folder_hdr.setContentsMargins(0, 0, 0, 0)
        folder_hdr.setSpacing(4)
        self.lbl_import_folder_title = QLabel("Import Folder:")
        set_semantic_role(self.lbl_import_folder_title, "info", is_dark=self.is_dark_mode)
        self.lbl_import_folder_title.setStyleSheet(
            f"color: {semantic_colors(self.is_dark_mode)['info']}; font-weight: 700;"
        )
        folder_hdr.addWidget(self.lbl_import_folder_title, 0)

        self.lbl_import_folder = QLabel("Not set")
        self.lbl_import_folder.setMinimumWidth(0)
        self.lbl_import_folder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_import_folder.setToolTip("No import folder set. Click 'Set Folder…' to import and track a directory.")
        set_semantic_role(self.lbl_import_folder, "muted", is_dark=self.is_dark_mode)
        folder_hdr.addWidget(self.lbl_import_folder, 1)

        self.btn_clear_import_folder = QPushButton()
        self.btn_clear_import_folder.setFixedSize(22, 20)
        self.btn_clear_import_folder.setToolTip("Clear import folder link (keeps currently loaded scans)")
        self.btn_clear_import_folder.setAccessibleName("Clear import folder")
        self.btn_clear_import_folder.setEnabled(False)
        self.btn_clear_import_folder.clicked.connect(self.clear_import_folder_requested.emit)
        folder_hdr.addWidget(self.btn_clear_import_folder, 0)
        folder_layout.addLayout(folder_hdr)

        folder_btn_row = FlowLayout(margin=0, h_spacing=4, v_spacing=4)

        self.btn_set_import_folder = QPushButton("Set Folder…")
        self.btn_set_import_folder.setToolTip(
            "Choose a folder as the import directory and import all supported scan files in it (Ctrl+Shift+I)"
        )
        self.btn_set_import_folder.clicked.connect(self.set_import_folder_requested.emit)
        folder_btn_row.addWidget(self.btn_set_import_folder)

        self.btn_refresh_import_folder = QPushButton("Refresh")
        self.btn_refresh_import_folder.setToolTip(
            "Refresh the import folder: load new files, re-import changed/resized files, and remove deleted ones (Shift+F5)"
        )
        self.btn_refresh_import_folder.setEnabled(False)
        self.btn_refresh_import_folder.clicked.connect(self.refresh_import_folder_requested.emit)
        folder_btn_row.addWidget(self.btn_refresh_import_folder)

        folder_layout.addLayout(folder_btn_row)
        exp_layout.addWidget(self.import_folder_frame)

        # 3. List of loaded scans with checkboxes for chart overlay
        self.list_files = QListWidget()
        self.list_files.setMinimumSize(0, 60)
        self.list_files.setAccessibleName("Loaded scans list")
        self.list_files.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list_files.currentItemChanged.connect(self._on_current_item_changed)
        self.list_files.itemChanged.connect(self._on_item_check_changed)
        self.lbl_header.setBuddy(self.list_files)
        self._shortcut_unload = QShortcut(QKeySequence.StandardKey.Delete, self.list_files)
        self._shortcut_unload.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._shortcut_unload.activated.connect(self.unload_requested.emit)
        exp_layout.addWidget(self.list_files, 1)

        # 4. Chart Overlay Selection Controls
        grp_overlay = QGroupBox("Chart Overlay Controls")
        grp_layout = QVBoxLayout(grp_overlay)
        grp_layout.setContentsMargins(6, 10, 6, 6)
        grp_layout.setSpacing(6)

        self.lbl_overlay_hint = QLabel("☑ Tick box to include in Scan Chart overlay")
        set_semantic_role(self.lbl_overlay_hint, "muted", is_dark=self.is_dark_mode)
        self.lbl_overlay_hint.setWordWrap(True)
        self.lbl_overlay_hint.setMinimumWidth(0)
        self.lbl_overlay_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        grp_layout.addWidget(self.lbl_overlay_hint)

        btn_row = FlowLayout(margin=0, h_spacing=6, v_spacing=4)
        self.btn_select_all = QPushButton("Select All")
        self.btn_select_all.clicked.connect(self._select_all_overlay)
        self.btn_select_none = QPushButton("Clear All")
        self.btn_select_none.clicked.connect(self._select_none_overlay)
        btn_row.addWidget(self.btn_select_all)
        btn_row.addWidget(self.btn_select_none)
        grp_layout.addLayout(btn_row)

        exp_layout.addWidget(grp_overlay)

        # 5. Active File Info Card
        self.info_frame = QFrame()
        self.info_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.info_frame.setStyleSheet("""
            QFrame {
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 6px;
            }
        """)
        info_layout = QVBoxLayout(self.info_frame)
        info_layout.setContentsMargins(6, 6, 6, 6)
        info_layout.setSpacing(3)

        self.lbl_info_title = QLabel("Active Sample:")
        self.lbl_info_title.setWordWrap(True)
        self.lbl_info_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        set_semantic_role(self.lbl_info_title, "info", is_dark=self.is_dark_mode)
        self.lbl_info_title.setStyleSheet(
            f"color: {semantic_colors(self.is_dark_mode)['info']}; font-weight: 700;"
        )
        info_layout.addWidget(self.lbl_info_title)

        self.lbl_info_desc = QLabel("No file active")
        set_semantic_role(self.lbl_info_desc, "muted", is_dark=self.is_dark_mode)
        self.lbl_info_desc.setStyleSheet("color: #334155;")
        self.lbl_info_desc.setWordWrap(True)
        self.lbl_info_desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        info_layout.addWidget(self.lbl_info_desc)

        exp_layout.addWidget(self.info_frame)
        exp_scroll.setWidget(exp_inner)
        exp_outer.addWidget(exp_scroll, 1)
        main_layout.addWidget(self.expanded_container, 1)

        # ---------------- 2. Minimized State Strip Container ----------------
        self.minimized_container = QWidget()
        self.minimized_container.setMinimumSize(0, 0)
        self.minimized_container.setVisible(False)
        self.minimized_container.setCursor(Qt.CursorShape.PointingHandCursor)
        self.minimized_container.setToolTip("Click to expand sidebar (Ctrl+B)")

        mini_layout = QVBoxLayout(self.minimized_container)
        mini_layout.setContentsMargins(3, 8, 3, 8)
        mini_layout.setSpacing(10)
        mini_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.btn_expand = QPushButton()
        self.btn_expand.setIcon(icons.get_icon("panel_left_open", is_dark=self.is_dark_mode))
        self.btn_expand.setToolTip("Expand Sidebar (Ctrl+B)")
        self.btn_expand.setAccessibleName("Expand loaded scans sidebar")
        self.btn_expand.setFixedSize(28, 26)
        self.btn_expand.clicked.connect(self.toggle_minimized)
        mini_layout.addWidget(self.btn_expand)

        self.lbl_mini_count = QLabel("0")
        self.lbl_mini_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_mini_count.setToolTip("Loaded Scans Count — Click to Expand")
        set_semantic_role(self.lbl_mini_count, "muted", is_dark=self.is_dark_mode)
        self.lbl_mini_count.setStyleSheet(
            "background-color: #0369a1; color: #ffffff; border-radius: 9px; "
            "font-weight: 700; min-width: 18px; min-height: 18px; padding: 0 4px;"
        )
        mini_layout.addWidget(self.lbl_mini_count, 0, Qt.AlignmentFlag.AlignHCenter)

        mini_layout.addStretch(1)
        main_layout.addWidget(self.minimized_container)

    def mousePressEvent(self, event) -> None:
        if self.is_minimized and event.button() == Qt.MouseButton.LeftButton:
            self.toggle_minimized()
            return
        super().mousePressEvent(event)

    def toggle_minimized(self) -> None:
        self.set_minimized(not self.is_minimized)

    def set_minimized(self, minimized: bool) -> None:
        if self.is_minimized == minimized:
            return
        self.is_minimized = minimized
        splitter = self.parent() if (self.parent() and hasattr(self.parent(), "sizes")) else None

        if self.is_minimized:
            if splitter is not None:
                cur_w = self.width()
                if cur_w > 80:
                    self._last_expanded_width = cur_w
            self.expanded_container.setVisible(False)
            self.minimized_container.setVisible(True)
            self.setFixedWidth(34)
            if splitter is not None:
                tot = sum(splitter.sizes())
                splitter.setSizes([34, max(50, tot - 34)])
        else:
            self.setMinimumWidth(0)
            self.setMaximumWidth(16777215)
            self.minimized_container.setVisible(False)
            self.expanded_container.setVisible(True)
            if splitter is not None:
                tot = sum(splitter.sizes())
                target_w = self._last_expanded_width if self._last_expanded_width >= 180 else 280
                if tot > 0:
                    target_w = min(target_w, max(40, tot // 3))
                splitter.setSizes([target_w, max(50, tot - target_w)])

        self.minimized_changed.emit(self.is_minimized)

    def set_import_folder(self, folder: Path | str | None) -> None:
        """Update the displayed import directory and refresh button enabled states."""
        self._import_folder = Path(folder).resolve() if folder else None
        if self._import_folder is not None:
            short = self._import_folder.name or str(self._import_folder)
            self.lbl_import_folder.setText(short)
            self.lbl_import_folder.setToolTip(f"Import folder:\n{self._import_folder}")
            self.btn_refresh_import_folder.setEnabled(True)
            self.btn_clear_import_folder.setEnabled(True)
        else:
            self.lbl_import_folder.setText("Not set")
            self.lbl_import_folder.setToolTip(
                "No import folder set. Click 'Set Folder…' to import and track a directory."
            )
            self.btn_refresh_import_folder.setEnabled(False)
            self.btn_clear_import_folder.setEnabled(False)
        self._apply_import_folder_label_style()
        self._refresh_auto_status_label()

    def set_auto_refresh_status(self, enabled: bool, interval_s: int) -> None:
        """Show a subtle indicator when import folder auto-refresh is enabled."""
        self._auto_refresh_enabled = bool(enabled)
        self._auto_refresh_interval_s = max(5, int(interval_s))
        self._refresh_auto_status_label()

    def _refresh_auto_status_label(self) -> None:
        enabled = getattr(self, "_auto_refresh_enabled", False)
        interval_s = getattr(self, "_auto_refresh_interval_s", 30)
        if enabled and self._import_folder is not None:
            label_int = f"{interval_s // 60}m" if interval_s >= 60 and interval_s % 60 == 0 else f"{interval_s}s"
            self.lbl_import_folder_title.setText(f"Import Folder (Auto {label_int}):")
            self.btn_refresh_import_folder.setToolTip(
                f"Auto-refresh active every {label_int}. Click to refresh immediately (Shift+F5)"
            )
        else:
            self.lbl_import_folder_title.setText("Import Folder:")
            self.btn_refresh_import_folder.setToolTip(
                "Refresh the import folder: load new files, re-import changed/resized files, and remove deleted ones (Shift+F5)"
            )

    def _apply_import_folder_label_style(self) -> None:
        if self._import_folder is not None:
            color = "#e2e8f0" if self.is_dark_mode else "#1e293b"
            self.lbl_import_folder.setProperty("role", "muted")
            self.lbl_import_folder.setStyleSheet(f"color: {color}; font-weight: 600;")
        else:
            set_semantic_role(self.lbl_import_folder, "muted", is_dark=self.is_dark_mode)

    def get_check_state(self, key: str) -> bool | None:
        """Return True/False for ``key``'s overlay checkbox, or None if not in the list."""
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                return it.checkState() == Qt.CheckState.Checked
        return None

    def replace_file(
        self,
        old_key: str,
        scan_data: ScanData,
        is_checked: bool = True,
        make_active: bool = False,
    ) -> None:
        """Replace ``old_key`` in-place with ``scan_data`` (preserving list position)."""
        new_key = str(scan_data.file_path) if scan_data.file_path else old_key
        if old_key != new_key and old_key in self._scans:
            del self._scans[old_key]
        self._scans[new_key] = scan_data

        self.list_files.blockSignals(True)
        replaced = False
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == old_key:
                it.setData(Qt.ItemDataRole.UserRole, new_key)
                it.setText(self._format_scan_text(scan_data))
                it.setToolTip(f"{scan_data.metadata.title}\n{scan_data.file_path}")
                it.setCheckState(Qt.CheckState.Checked if is_checked else Qt.CheckState.Unchecked)
                replaced = True
                break
        if not replaced:
            item = QListWidgetItem(self._format_scan_text(scan_data))
            item.setData(Qt.ItemDataRole.UserRole, new_key)
            item.setToolTip(f"{scan_data.metadata.title}\n{scan_data.file_path}")
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEnabled
            )
            item.setCheckState(Qt.CheckState.Checked if is_checked else Qt.CheckState.Unchecked)
            self.list_files.addItem(item)

        self.lbl_header.setText(f"Loaded Scans ({len(self._scans)})")
        self.lbl_mini_count.setText(str(len(self._scans)))
        self.list_files.blockSignals(False)

        if self._active_key == old_key:
            self._active_key = new_key
            self._update_info_card(scan_data)
        if make_active or self._active_key is None:
            self.set_active_key(new_key)

        self._emit_checked_list()

    def _format_scan_text(self, scan: ScanData) -> str:
        name = scan.display_name or (Path(scan.file_path).name if scan.file_path else "Scan")
        run_str = f"#{scan.metadata.run_number}" if scan.metadata.run_number else ""
        sub_str = f" - {scan.metadata.subtitle}" if scan.metadata.subtitle else ""
        if run_str:
            return f"{name} ({run_str}{sub_str})"
        return f"{name}{sub_str}"

    def add_file(self, scan_data: ScanData, is_checked: bool = True, make_active: bool = True) -> None:
        """Add or update a scan in the global session list."""
        key = str(scan_data.file_path) if scan_data.file_path else f"scan_{len(self._scans)+1}"
        self._scans[key] = scan_data

        self.list_files.blockSignals(True)
        found_item: QListWidgetItem | None = None
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                found_item = it
                break

        if found_item is None:
            item = QListWidgetItem(self._format_scan_text(scan_data))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(f"{scan_data.metadata.title}\n{scan_data.file_path}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if is_checked else Qt.CheckState.Unchecked)
            self.list_files.addItem(item)
            target_item = item
        else:
            found_item.setText(self._format_scan_text(scan_data))
            found_item.setToolTip(f"{scan_data.metadata.title}\n{scan_data.file_path}")
            if is_checked:
                found_item.setCheckState(Qt.CheckState.Checked)
            target_item = found_item

        self.lbl_header.setText(f"Loaded Scans ({len(self._scans)})")
        self.lbl_mini_count.setText(str(len(self._scans)))
        self.list_files.blockSignals(False)

        if make_active or self._active_key is None:
            self.set_active_key(key)

        self._emit_checked_list()

    def remove_file(self, file_path: str) -> None:
        """Remove a file from the session list."""
        key = str(file_path)
        if key in self._scans:
            del self._scans[key]

        self.list_files.blockSignals(True)
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.list_files.takeItem(i)
                break
        self.list_files.blockSignals(False)

        self.lbl_header.setText(f"Loaded Scans ({len(self._scans)})")
        self.lbl_mini_count.setText(str(len(self._scans)))

        if self._active_key == key:
            if self.list_files.count() > 0:
                next_key = self.list_files.item(0).data(Qt.ItemDataRole.UserRole)
                self.set_active_key(next_key)
            else:
                self._active_key = None
                self._update_info_card(None)

        self._emit_checked_list()

    def clear_all(self) -> None:
        """Clear all session files."""
        self._scans.clear()
        self._active_key = None
        self.list_files.blockSignals(True)
        self.list_files.clear()
        self.list_files.blockSignals(False)
        self.lbl_header.setText("Loaded Scans (0)")
        self.lbl_mini_count.setText("0")
        self._update_info_card(None)
        self._emit_checked_list()

    def set_active_key(self, key: str, emit_signal: bool = True) -> None:
        """Set the active scan by file path key."""
        self._active_key = key
        self.list_files.blockSignals(True)
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.list_files.setCurrentItem(it)
                break
        self.list_files.blockSignals(False)

        scan = self._scans.get(key)
        self._update_info_card(scan)
        if emit_signal:
            self.active_file_changed.emit(key)

    def ordered_keys(self) -> list[str]:
        """Return all loaded file path keys in their current sidebar display order."""
        keys: list[str] = []
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            k = it.data(Qt.ItemDataRole.UserRole)
            if k:
                keys.append(str(k))
        return keys

    def get_checked_keys(self) -> list[str]:
        """Return list of file path keys currently checked for chart overlay."""
        checked = []
        for i in range(self.list_files.count()):
            it = self.list_files.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                k = it.data(Qt.ItemDataRole.UserRole)
                if k:
                    checked.append(k)
        return checked

    def _on_current_item_changed(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        if current is not None:
            key = current.data(Qt.ItemDataRole.UserRole)
            if key and key != self._active_key:
                self.set_active_key(key)

    def _on_item_check_changed(self, item: QListWidgetItem) -> None:
        self._emit_checked_list()

    def _select_all_overlay(self) -> None:
        self.list_files.blockSignals(True)
        for i in range(self.list_files.count()):
            self.list_files.item(i).setCheckState(Qt.CheckState.Checked)
        self.list_files.blockSignals(False)
        self._emit_checked_list()

    def _select_none_overlay(self) -> None:
        self.list_files.blockSignals(True)
        for i in range(self.list_files.count()):
            self.list_files.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.list_files.blockSignals(False)
        self._emit_checked_list()

    def _emit_checked_list(self) -> None:
        keys = self.get_checked_keys()
        self.overlay_selection_changed.emit(keys)

    def _update_info_card(self, scan: ScanData | None) -> None:
        if scan is None:
            self.lbl_info_title.setText("Active Sample:")
            self.lbl_info_desc.setText("No file active")
            return

        name = scan.display_name or (Path(scan.file_path).name if scan.file_path else "Scan")
        run_str = f"Run #{scan.metadata.run_number}" if scan.metadata.run_number else ""
        n_steps = len(next(iter(scan.variables.values())).data) if scan.variables else 0
        title = scan.metadata.title or "(untitled)"
        sub = scan.metadata.subtitle

        self.lbl_info_title.setText(f"Active: {name} {f'({run_str})' if run_str else ''}")
        safe_title = html.escape(title[:50])
        sub_html = f"<b>Subtitle:</b> {html.escape(sub[:60])}<br>" if sub else ""
        if scan.is_reduced and scan.reduced_info is not None:
            info = scan.reduced_info
            ch_list = [html.escape(c.channel or "NR") for c in info.channels.values()]
            self.lbl_info_desc.setText(
                f"<b>Title:</b> {safe_title}<br>"
                f"{sub_html}"
                f"<b>Channels:</b> {', '.join(ch_list)} &bull; <b>Points:</b> {n_steps}"
            )
        else:
            pol_mode = detect_scan_polarization_mode(scan)
            pol_label = {
                "4ch": "4-ch PNR",
                "2ch": "2-ch PNR",
                "nr": "NR (unpolarized)",
            }[pol_mode]
            self.lbl_info_desc.setText(
                f"<b>Title:</b> {safe_title}<br>"
                f"{sub_html}"
                f"<b>Polarization:</b> {pol_label} &bull; <b>Scan steps:</b> {n_steps} &bull; <b>Motors:</b> {len(scan.motors)}"
            )

    def set_theme(self, is_dark: bool) -> None:
        """Update vector icons and theme colors."""
        self.is_dark_mode = is_dark
        colors = semantic_colors(is_dark)
        self.btn_open.setIcon(icons.get_icon("file_plus", is_dark=is_dark))
        self.btn_unload.setIcon(icons.get_icon("x_circle", is_dark=is_dark))
        self.btn_set_import_folder.setIcon(icons.get_icon("folder", is_dark=is_dark))
        self.btn_refresh_import_folder.setIcon(icons.get_icon("refresh_cw", is_dark=is_dark))
        self.btn_clear_import_folder.setIcon(icons.get_icon("x_circle", is_dark=is_dark))
        self.btn_minimize.setIcon(icons.get_icon("panel_left_close", is_dark=is_dark))
        self.btn_expand.setIcon(icons.get_icon("panel_left_open", is_dark=is_dark))

        set_semantic_role(self.lbl_header, "section-title", is_dark=is_dark)
        set_semantic_role(self.lbl_overlay_hint, "muted", is_dark=is_dark)
        set_semantic_role(self.lbl_import_folder_title, "info", is_dark=is_dark)
        self.lbl_import_folder_title.setStyleSheet(f"color: {colors['info']}; font-weight: 700;")
        set_semantic_role(self.lbl_info_title, "info", is_dark=is_dark)
        self.lbl_info_title.setStyleSheet(f"color: {colors['info']}; font-weight: 700;")
        set_semantic_role(self.lbl_info_desc, "muted", is_dark=is_dark)
        set_semantic_role(self.lbl_mini_count, "muted", is_dark=is_dark)

        if is_dark:
            self.minimized_container.setStyleSheet("background-color: #0f172a; border-right: 1px solid #334155;")
            self.lbl_mini_count.setStyleSheet(
                f"background-color: {colors['accent']}; color: #0f172a; border-radius: 9px; "
                "font-weight: 700; min-width: 18px; min-height: 18px; padding: 0 4px;"
            )
            self.import_folder_frame.setStyleSheet("""
                QFrame#importFolderFrame {
                    background-color: #0f172a;
                    border: 1px solid #334155;
                    border-radius: 6px;
                }
            """)
            self.info_frame.setStyleSheet("""
                QFrame {
                    background-color: #0f172a;
                    border: 1px solid #334155;
                    border-radius: 6px;
                    padding: 6px;
                }
            """)
            self.lbl_info_desc.setStyleSheet("color: #cbd5e1;")
        else:
            self.minimized_container.setStyleSheet("background-color: #f1f5f9; border-right: 1px solid #cbd5e1;")
            self.lbl_mini_count.setStyleSheet(
                f"background-color: {colors['accent']}; color: #ffffff; border-radius: 9px; "
                "font-weight: 700; min-width: 18px; min-height: 18px; padding: 0 4px;"
            )
            self.import_folder_frame.setStyleSheet("""
                QFrame#importFolderFrame {
                    background-color: #f8fafc;
                    border: 1px solid #cbd5e1;
                    border-radius: 6px;
                }
            """)
            self.info_frame.setStyleSheet("""
                QFrame {
                    background-color: #f1f5f9;
                    border: 1px solid #cbd5e1;
                    border-radius: 6px;
                    padding: 6px;
                }
            """)
            self.lbl_info_desc.setStyleSheet("color: #334155;")
        self._apply_import_folder_label_style()
