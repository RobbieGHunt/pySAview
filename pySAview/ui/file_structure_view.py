"""Aesthetic File structure explorer tab for NeXus / HDF5 hierarchies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.models import DatasetPreview, NodeInfo
from pySAview.core.nexus_reader import NexusReader
from pySAview.ui import icons
from pySAview.ui.plot_tools import install_context_export
from pySAview.ui.theme import apply_plot_font_size, apply_plot_theme, get_safe_colormap


class FileStructureView(QWidget):
    """Interactive hierarchy browser and dataset inspector with modern Lucide icons."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.reader: NexusReader | None = None
        self._owns_reader: bool = False
        self._pending_root_expand: bool = False
        self._reduced_previews: dict[str, tuple[NodeInfo, DatasetPreview]] = {}
        self.session_source_paths = lambda: []  # every loaded file; set by the main window
        self.is_dark_mode: bool = False
        self._current_node: NodeInfo | None = None
        self.is_tree_minimized: bool = False
        self._last_tree_width: int = 390
        self._init_ui()

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.setMinimumSize(0, 0)
        self.splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        main_layout.addWidget(self.splitter)

        # ---------------- Left Panel: Tree & Search ----------------
        self.left_widget = QWidget()
        self.left_widget.setMinimumSize(0, 0)
        self.left_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        left_layout = QVBoxLayout(self.left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # 1. Expanded tree container
        self.tree_expanded_container = QWidget()
        self.tree_expanded_container.setMinimumSize(0, 0)
        tree_exp_layout = QVBoxLayout(self.tree_expanded_container)
        tree_exp_layout.setContentsMargins(0, 0, 0, 0)
        tree_exp_layout.setSpacing(8)

        # Search / filter header with minimize button
        search_box = QHBoxLayout()
        search_box.setSpacing(6)

        self.search_input = QLineEdit()
        self.search_input.setAccessibleName("Filter hierarchy by name or path")
        self.search_input.setMinimumWidth(0)
        self.search_input.setPlaceholderText("Filter hierarchy by name or path… (Ctrl+F)")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._on_search_text_changed)
        search_box.addWidget(self.search_input, 1)

        self.btn_collapse = QPushButton("Collapse")
        self.btn_collapse.setIcon(icons.get_icon("chevron_right", is_dark=self.is_dark_mode))
        self.btn_collapse.setToolTip("Collapse all tree groups")
        self.btn_collapse.clicked.connect(self._collapse_all)
        search_box.addWidget(self.btn_collapse)

        self.btn_minimize_tree = QPushButton()
        self.btn_minimize_tree.setAccessibleName("Minimize File Hierarchy Tree")
        self.btn_minimize_tree.setIcon(icons.get_icon("panel_left_close", is_dark=self.is_dark_mode))
        self.btn_minimize_tree.setToolTip("Minimize File Hierarchy Tree to left (free up horizontal space)")
        self.btn_minimize_tree.setFixedSize(28, 26)
        self.btn_minimize_tree.clicked.connect(self.toggle_tree_minimized)
        search_box.addWidget(self.btn_minimize_tree)

        tree_exp_layout.addLayout(search_box)

        # Hierarchy Tree with modern styling
        self.tree = QTreeWidget()
        self.tree.setAccessibleName("NeXus HDF5 file hierarchy")
        self.tree.setMinimumSize(0, 0)
        self.tree.setHeaderLabels(["Node", "Type & Shape", "NeXus Class"])
        self.tree.setIndentation(18)
        self.tree.setAnimated(True)
        self.tree.header().resizeSection(0, 260)
        self.tree.header().resizeSection(1, 150)
        self.tree.itemExpanded.connect(self._on_item_expanded)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        tree_exp_layout.addWidget(self.tree, 1)

        left_layout.addWidget(self.tree_expanded_container, 1)

        # 2. Minimized tree strip container
        self.tree_minimized_container = QWidget()
        self.tree_minimized_container.setMinimumSize(0, 0)
        self.tree_minimized_container.setVisible(False)
        self.tree_minimized_container.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tree_minimized_container.setToolTip("Click to expand File Hierarchy Tree")

        tree_mini_layout = QVBoxLayout(self.tree_minimized_container)
        tree_mini_layout.setContentsMargins(3, 8, 3, 8)
        tree_mini_layout.setSpacing(10)
        tree_mini_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.btn_expand_tree = QPushButton()
        self.btn_expand_tree.setAccessibleName("Expand File Hierarchy Tree")
        self.btn_expand_tree.setIcon(icons.get_icon("panel_left_open", is_dark=self.is_dark_mode))
        self.btn_expand_tree.setToolTip("Expand File Hierarchy Tree")
        self.btn_expand_tree.setFixedSize(28, 26)
        self.btn_expand_tree.clicked.connect(self.toggle_tree_minimized)
        tree_mini_layout.addWidget(self.btn_expand_tree)

        tree_mini_layout.addStretch(1)
        left_layout.addWidget(self.tree_minimized_container)

        self.splitter.addWidget(self.left_widget)

        # ---------------- Right Panel: Node Details & Previews ----------------
        right_widget = QWidget()
        right_widget.setMinimumSize(0, 0)
        right_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(True)
        self.right_splitter.setMinimumSize(0, 0)
        self.right_splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        # 1. Node metadata card
        meta_group = QGroupBox("Node Information & Attributes")
        meta_group.setMinimumSize(0, 0)
        meta_layout = QVBoxLayout(meta_group)
        meta_layout.setContentsMargins(10, 14, 10, 10)
        meta_layout.setSpacing(8)

        path_row = QHBoxLayout()
        self.lbl_path = QLabel("Select a node from the hierarchy tree to view details.")
        self.lbl_path.setWordWrap(True)
        self.lbl_path.setMinimumWidth(0)
        self.lbl_path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_path.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.lbl_path.setStyleSheet("font-weight: 600; font-family: monospace;")
        path_row.addWidget(self.lbl_path, 1)

        self.btn_copy = QPushButton("Copy Path")
        self.btn_copy.setAccessibleName("Copy selected HDF5 node path")
        self.btn_copy.setIcon(icons.get_icon("copy", is_dark=self.is_dark_mode))
        self.btn_copy.clicked.connect(self._copy_current_path)
        path_row.addWidget(self.btn_copy)
        meta_layout.addLayout(path_row)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setMinimumWidth(0)
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        meta_layout.addWidget(self.lbl_summary)

        # Attributes table (resizable via vertical splitter; no hard 135 px clip)
        self.attr_table = QTableWidget(0, 2)
        self.attr_table.setAccessibleName("HDF5 node attributes")
        self.attr_table.setMinimumSize(0, 0)
        self.attr_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.attr_table.setAlternatingRowColors(True)
        self.attr_table.setHorizontalHeaderLabels(["Attribute Name", "Value"])
        self.attr_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.attr_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        meta_layout.addWidget(self.attr_table, 1)

        self.right_splitter.addWidget(meta_group)

        # 2. Dataset Visual & Tabular Preview
        preview_group = QGroupBox("Data Preview & Inspection")
        preview_group.setMinimumSize(0, 0)
        prev_layout = QVBoxLayout(preview_group)
        prev_layout.setContentsMargins(10, 14, 10, 10)

        self.prev_tabs = QTabWidget()
        self.prev_tabs.setMinimumSize(0, 0)
        self.prev_tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.prev_tabs.setUsesScrollButtons(True)
        self.prev_tabs.tabBar().setExpanding(False)

        # Tab 1: Visual Plot
        tab_visual = QWidget()
        vis_layout = QVBoxLayout(tab_visual)
        vis_layout.setContentsMargins(6, 6, 6, 6)

        vis_controls = QHBoxLayout()
        self.chk_log_y = QCheckBox("Log Scale")
        self.chk_log_y.toggled.connect(self._on_log_toggled)
        vis_controls.addWidget(self.chk_log_y)

        self.lbl_stats = QLabel("")
        self.lbl_stats.setMinimumWidth(0)
        self.lbl_stats.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_stats.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._apply_stats_style()
        vis_controls.addWidget(self.lbl_stats, 1)
        vis_layout.addLayout(vis_controls)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setMinimumSize(0, 0)
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        apply_plot_theme(self.plot_widget, self.is_dark_mode)
        vis_layout.addWidget(self.plot_widget, 1)
        install_context_export(
            self.plot_widget,
            lambda: (self.reader.path.stem + "_preview.png") if self.reader is not None else "preview.png",
            lambda: ([str(self.reader.path)] if self.reader is not None else []) + list(self.session_source_paths()))

        self.text_preview = QTextEdit()
        self.text_preview.setMinimumSize(0, 0)
        self.text_preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.text_preview.setReadOnly(True)
        self.text_preview.setVisible(False)
        vis_layout.addWidget(self.text_preview, 1)

        self.prev_tabs.addTab(tab_visual, "Visual Chart / Image")

        # Tab 2: Tabular Grid
        tab_table = QWidget()
        tbl_layout = QVBoxLayout(tab_table)
        tbl_layout.setContentsMargins(6, 6, 6, 6)
        self.data_table = QTableWidget()
        self.data_table.setMinimumSize(0, 0)
        self.data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        tbl_layout.addWidget(self.data_table)
        self.prev_tabs.addTab(tab_table, "Spreadsheet Table")

        prev_layout.addWidget(self.prev_tabs, 1)
        self.right_splitter.addWidget(preview_group)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 3)
        self.right_splitter.setSizes([210, 480])
        right_layout.addWidget(self.right_splitter, 1)

        self.splitter.addWidget(right_widget)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([390, 660])

        self.shortcut_find = QShortcut(QKeySequence.StandardKey.Find, self)
        self.shortcut_find.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.shortcut_find.activated.connect(self.focus_search)

    def focus_search(self) -> None:
        """Expand the hierarchy panel if minimized and focus the search filter (Ctrl+F)."""
        if self.is_tree_minimized:
            self.set_tree_minimized(False)
        self.search_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search_input.selectAll()

    def _apply_stats_style(self) -> None:
        accent = "#38bdf8" if self.is_dark_mode else "#0369a1"
        self.lbl_stats.setStyleSheet(f"color: {accent}; font-weight: 600;")

    def mousePressEvent(self, event) -> None:
        if self.is_tree_minimized and event.button() == Qt.MouseButton.LeftButton:
            if hasattr(self, "left_widget") and self.left_widget.geometry().contains(event.pos()):
                self.toggle_tree_minimized()
                return
        super().mousePressEvent(event)

    def toggle_tree_minimized(self) -> None:
        self.set_tree_minimized(not self.is_tree_minimized)

    def set_tree_minimized(self, minimized: bool) -> None:
        if self.is_tree_minimized == minimized:
            return
        self.is_tree_minimized = minimized
        if self.is_tree_minimized:
            cur_w = self.left_widget.width()
            if cur_w > 80:
                self._last_tree_width = cur_w
            self.tree_expanded_container.setVisible(False)
            self.tree_minimized_container.setVisible(True)
            self.left_widget.setFixedWidth(34)
            tot = sum(self.splitter.sizes())
            self.splitter.setSizes([34, max(50, tot - 34)])
        else:
            self.left_widget.setMinimumWidth(0)
            self.left_widget.setMaximumWidth(16777215)
            self.tree_minimized_container.setVisible(False)
            self.tree_expanded_container.setVisible(True)
            tot = sum(self.splitter.sizes())
            target_w = self._last_tree_width if self._last_tree_width >= 200 else 390
            if tot > 0:
                target_w = min(target_w, max(40, tot // 2))
            self.splitter.setSizes([target_w, max(50, tot - target_w)])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._pending_root_expand and self.reader is not None:
            self._expand_root_items()

    def set_reader(self, reader: NexusReader | None, *, owned: bool = False) -> None:
        """Bind an existing read-only NexusReader (or None) to the hierarchy viewer."""
        if self.reader is not None and self._owns_reader and self.reader is not reader:
            self.reader.close()
        self.reader = reader
        self._owns_reader = bool(owned and reader is not None)
        self._reduced_previews.clear()
        self._current_node = None
        if self.search_input.text():
            self.search_input.blockSignals(True)
            self.search_input.clear()
            self.search_input.blockSignals(False)
        self._populate_root()

    def set_reduced_scan(self, scan_data) -> None:
        """Show a read-only tree of channels and summary text for a pre-reduced pySAred scan."""
        self.close()
        self.tree.clear()
        self._reduced_previews.clear()
        self._current_node = None
        if self.search_input.text():
            self.search_input.blockSignals(True)
            self.search_input.clear()
            self.search_input.blockSignals(False)
        self.plot_widget.clear()
        self.lbl_stats.setText("")
        self.data_table.clear()
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)
        self.attr_table.setRowCount(0)

        info = getattr(scan_data, "reduced_info", None)
        if info is None:
            self.lbl_path.setText("No file hierarchy available.")
            self.lbl_summary.setText("")
            return

        root_node = NodeInfo(
            path="/reduced",
            name=scan_data.display_name or info.base_name,
            kind="group",
            n_children=len(info.channels) + (1 if info.summary is not None else 0),
            attrs={
                "format": f"pySAred {info.mode}",
                "angle_mode": info.angle_mode,
                "wavelength": f"{info.wavelength:g} Å" if info.wavelength else "unspecified",
            },
        )
        root_item = self._create_tree_item(root_node)

        for ch_key, ch in info.channels.items():
            ch_name = ch.channel or "unpolarized"
            cols = [ch.angle, ch.intensity, ch.uncertainty]
            col_names = [info.angle_mode, "I", "dI"]
            if ch.resolution is not None:
                cols.append(ch.resolution)
                col_names.append("Resolution_sigma")
            table = np.column_stack(cols)
            node_path = f"/reduced/channels/{ch_name}"
            attrs = {
                "channel": ch_name,
                "file": Path(ch.source_path).name,
                "columns": ", ".join(col_names),
                "angle_mode": ch.angle_mode,
                "points": str(len(ch.intensity)),
            }
            node = NodeInfo(
                path=node_path,
                name=f"{ch_name} ({Path(ch.source_path).name})",
                kind="dataset",
                shape=table.shape,
                dtype=str(table.dtype),
                attrs=attrs,
            )
            stats = {}
            if ch.intensity.size > 0:
                stats = {
                    "min": float(np.nanmin(ch.intensity)),
                    "max": float(np.nanmax(ch.intensity)),
                    "mean": float(np.nanmean(ch.intensity)),
                }
            prev = DatasetPreview(
                path=node_path,
                shape=table.shape,
                dtype=str(table.dtype),
                data=table,
                text=None,
                truncated=False,
                stats=stats,
                attrs=attrs,
            )
            self._reduced_previews[node_path] = (node, prev)
            root_item.addChild(self._create_tree_item(node))

        if info.summary is not None:
            sum_path = "/reduced/summary"
            sum_attrs = {
                "file": Path(info.summary.summary_path).name,
                "reduction_mode": info.summary.reduction_mode or info.mode,
                "export_angle": info.summary.export_angle or info.angle_mode,
            }
            sum_node = NodeInfo(
                path=sum_path,
                name=Path(info.summary.summary_path).name,
                kind="dataset",
                shape=(len(info.summary.raw_text.splitlines()),),
                dtype="text",
                attrs=sum_attrs,
            )
            sum_prev = DatasetPreview(
                path=sum_path,
                shape=sum_node.shape or (),
                dtype="text",
                data=None,
                text=info.summary.raw_text,
                truncated=False,
                stats={},
                attrs=sum_attrs,
            )
            self._reduced_previews[sum_path] = (sum_node, sum_prev)
            root_item.addChild(self._create_tree_item(sum_node))

        self.tree.addTopLevelItem(root_item)
        root_item.setExpanded(True)
        self.lbl_path.setText(f"pySAred Reduced Scan: {scan_data.display_name or info.base_name}")
        self.lbl_summary.setText(
            f"Pre-reduced text data ({len(info.channels)} channel{'s' if len(info.channels) != 1 else ''}, "
            f"{info.angle_mode}). Select a channel or summary node to inspect."
        )

    def set_file(self, path: Path | str) -> None:
        """Load a new NeXus file into the hierarchy viewer."""
        self.set_reader(NexusReader(path), owned=True)

    def set_theme(self, is_dark: bool) -> None:
        """Update styling for dark or light mode."""
        self.is_dark_mode = is_dark
        self.btn_collapse.setIcon(icons.get_icon("chevron_right", is_dark=is_dark))
        self.btn_copy.setIcon(icons.get_icon("copy", is_dark=is_dark))
        self.btn_minimize_tree.setIcon(icons.get_icon("panel_left_close", is_dark=is_dark))
        self.btn_expand_tree.setIcon(icons.get_icon("panel_left_open", is_dark=is_dark))
        self._apply_stats_style()
        if is_dark:
            self.tree_minimized_container.setStyleSheet("background-color: #0f172a; border-right: 1px solid #334155;")
        else:
            self.tree_minimized_container.setStyleSheet("background-color: #f1f5f9; border-right: 1px solid #cbd5e1;")
        apply_plot_theme(self.plot_widget, is_dark, font_size_pt=getattr(self, "_plot_font_size", None))
        self._update_tree_icons()
        if self._current_node is not None:
            self._display_node(self._current_node)

    def set_plot_font_size(self, size_pt: float) -> None:
        """Apply consistent axis & tick font size to the preview plot."""
        self._plot_font_size = float(size_pt)
        apply_plot_font_size(self.plot_widget, self.is_dark_mode, self._plot_font_size)

    def close(self) -> None:
        """Detach (and close if owned) the underlying HDF5 file handle."""
        if self.reader is not None:
            if self._owns_reader:
                self.reader.close()
            self.reader = None
            self._owns_reader = False
        self._pending_root_expand = False

    def clear_view(self) -> None:
        """Reset tree and all node detail / preview panels to empty state."""
        self.close()
        self._reduced_previews = {}
        self._current_node = None
        self.tree.clear()
        self.lbl_path.setText("Select a node from the hierarchy tree to view details.")
        self.lbl_summary.setText("")
        self.attr_table.setRowCount(0)
        self.plot_widget.clear()
        self.plot_widget.setVisible(True)
        self.text_preview.clear()
        self.text_preview.setVisible(False)
        self.lbl_stats.setText("")
        self.data_table.clear()
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)

    def _collapse_all(self) -> None:
        self.tree.collapseAll()

    def _expand_root_items(self) -> None:
        self._pending_root_expand = False
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top:
                top.setExpanded(True)

    def _populate_root(self) -> None:
        self.tree.clear()
        self._pending_root_expand = False
        if self.reader is None:
            return

        roots = self.reader.list_children("/")
        for r in roots:
            item = self._create_tree_item(r)
            if r.kind == "group":
                item.addChild(QTreeWidgetItem(["Loading...", "", ""]))
            self.tree.addTopLevelItem(item)

        # Defer expanding /entry0 (which walks all child nodes and attributes) until the tab is visible.
        if self.isVisible():
            self._expand_root_items()
        else:
            self._pending_root_expand = True

    def _create_tree_item(self, node: NodeInfo) -> QTreeWidgetItem:
        nx_class = node.attrs.get("NX_class", "")
        if node.kind == "group":
            col0 = node.name
            col1 = f"Group ({node.n_children})"
            icon_name = "database" if node.path in ("/", "/entry0") else "folder"
        else:
            col0 = node.name
            if node.shape:
                shape_str = " × ".join(str(d) for d in node.shape)
                col1 = f"{node.dtype} [{shape_str}]"
            else:
                col1 = f"{node.dtype} (scalar)"
            icon_name = "binary"

        item = QTreeWidgetItem([col0, col1, nx_class])
        item.setIcon(0, icons.get_icon(icon_name, is_dark=self.is_dark_mode))
        item.setData(0, Qt.ItemDataRole.UserRole, node)
        return item

    def _update_tree_icons(self) -> None:
        """Refresh vector icon stroke colors upon theme change."""
        def _recurse(item: QTreeWidgetItem):
            node: NodeInfo = item.data(0, Qt.ItemDataRole.UserRole)
            if node is not None:
                if node.kind == "group":
                    ic_name = "database" if node.path in ("/", "/entry0") else "folder"
                else:
                    ic_name = "binary"
                item.setIcon(0, icons.get_icon(ic_name, is_dark=self.is_dark_mode))
            for i in range(item.childCount()):
                _recurse(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            _recurse(self.tree.topLevelItem(i))

    def _on_item_expanded(self, item: QTreeWidgetItem) -> None:
        node: NodeInfo = item.data(0, Qt.ItemDataRole.UserRole)
        if node is None or node.kind != "group" or self.reader is None:
            return

        if item.childCount() == 1 and "Loading..." in item.child(0).text(0):
            item.takeChildren()
            children = self.reader.list_children(node.path)
            for c in children:
                sub_item = self._create_tree_item(c)
                if c.kind == "group" and c.n_children > 0:
                    sub_item.addChild(QTreeWidgetItem(["Loading...", "", ""]))
                item.addChild(sub_item)

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        node: NodeInfo = item.data(0, Qt.ItemDataRole.UserRole)
        if node is None or (self.reader is None and not self._reduced_previews):
            return
        self._current_node = node
        self._display_node(node)

    def _on_current_item_changed(self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None) -> None:
        if current is None:
            return
        node: NodeInfo = current.data(0, Qt.ItemDataRole.UserRole)
        if node is None or node == self._current_node:
            return
        if self.reader is None and not self._reduced_previews:
            return
        self._current_node = node
        self._display_node(node)

    def _copy_current_path(self) -> None:
        if self._current_node is not None:
            QApplication.clipboard().setText(self._current_node.path)

    def _ensure_tree_materialized(self, item: QTreeWidgetItem | None) -> None:
        """Recursively replace lazy 'Loading...' placeholders so search inspects the whole HDF5 tree."""
        if item is None or self.reader is None:
            return
        if item.childCount() == 1 and item.child(0).data(0, Qt.ItemDataRole.UserRole) is None and "Loading..." in item.child(0).text(0):
            self._on_item_expanded(item)
        for i in range(item.childCount()):
            self._ensure_tree_materialized(item.child(i))

    def _on_search_text_changed(self, text: str) -> None:
        query = text.strip().lower()
        if query and self.reader is not None:
            if self._pending_root_expand:
                self._expand_root_items()
            for i in range(self.tree.topLevelItemCount()):
                self._ensure_tree_materialized(self.tree.topLevelItem(i))
        if not query:
            for i in range(self.tree.topLevelItemCount()):
                self._filter_tree_item(self.tree.topLevelItem(i), "")
            return

        for i in range(self.tree.topLevelItemCount()):
            self._filter_tree_item(self.tree.topLevelItem(i), query)

    def _filter_tree_item(self, item: QTreeWidgetItem | None, query: str) -> bool:
        if item is None:
            return False
        if not query:
            item.setHidden(False)
            for i in range(item.childCount()):
                self._filter_tree_item(item.child(i), "")
            return True

        node: NodeInfo = item.data(0, Qt.ItemDataRole.UserRole)
        if node is None:
            # Never match dummy 'Loading...' placeholder rows
            item.setHidden(True)
            return False
        match_self = query in node.name.lower() or query in node.path.lower()

        match_child = False
        for i in range(item.childCount()):
            if self._filter_tree_item(item.child(i), query):
                match_child = True

        visible = match_self or match_child
        item.setHidden(not visible)
        if visible and match_child:
            item.setExpanded(True)
        return visible

    def _display_node(self, node: NodeInfo) -> None:
        if self.reader is None and not self._reduced_previews:
            return

        self.lbl_path.setText(f"Path: {node.path}")
        summary = f"Kind: {node.kind.capitalize()}"
        if node.kind == "dataset":
            shape_str = f"[{' × '.join(str(d) for d in node.shape)}]" if node.shape else "Scalar"
            summary += f"  |  Shape: {shape_str}  |  Dtype: {node.dtype}"
        else:
            summary += f"  |  Children: {node.n_children}"
        self.lbl_summary.setText(summary)

        # Populate Attributes Table
        if self.reader is not None:
            attrs = self.reader.get_attributes(node.path)
        else:
            attrs = dict(node.attrs)
        self.attr_table.setRowCount(len(attrs))
        for row, (k, v) in enumerate(attrs.items()):
            self.attr_table.setItem(row, 0, QTableWidgetItem(k))
            self.attr_table.setItem(row, 1, QTableWidgetItem(str(v)))

        # Clear visual and table previews
        self.plot_widget.clear()
        self.lbl_stats.setText("")
        self.data_table.clear()
        self.data_table.setRowCount(0)
        self.data_table.setColumnCount(0)

        if node.kind == "group":
            self.plot_widget.setVisible(False)
            self.text_preview.setVisible(True)
            self.text_preview.setText(
                f"Group: {node.path}\nNumber of children: {node.n_children}\n\n"
                f"Expand this group in the tree view to inspect its child datasets and sub-groups."
            )
            return

        # It's a Dataset
        if self.reader is not None:
            prev: DatasetPreview = self.reader.read_preview(node.path)
        else:
            entry = self._reduced_previews.get(node.path)
            if entry is None:
                return
            _, prev = entry

        stats_parts: list[str] = []
        if prev.stats:
            stats_parts.append(
                f"Min: {prev.stats.get('min', 0):.4g}  |  Max: {prev.stats.get('max', 0):.4g}  |  Mean: {prev.stats.get('mean', 0):.4g}"
            )
        if prev.truncated and prev.text:
            stats_parts.append(prev.text)
        elif prev.truncated:
            stats_parts.append("(truncated preview)")

        # Visual preview
        is_empty_or_scalar = (
            prev.data is None
            or prev.data.size == 0
            or (prev.shape == () and prev.text is not None)
        )
        if is_empty_or_scalar:
            self.plot_widget.setVisible(False)
            self.text_preview.setVisible(True)
            self.text_preview.setText(prev.text or "(empty dataset)")
        elif prev.data is not None and prev.data.size > 0:
            self.text_preview.setVisible(False)
            self.plot_widget.setVisible(True)

            text_color = "#f1f5f9" if self.is_dark_mode else "#0f172a"
            pen_color = "#38bdf8" if self.is_dark_mode else "#0369a1"

            if self.reader is None and prev.data.ndim == 2 and prev.data.shape[1] in (3, 4):
                # 1D reduced reflectivity channel preview (angle vs intensity)
                x_col = prev.data[:, 0]
                y_col = prev.data[:, 1]
                self.plot_widget.setLabel("bottom", attrs.get("angle_mode", "Angle"), color=text_color)
                self.plot_widget.setLabel("left", "Reflectivity", color=text_color)
                if self.chk_log_y.isChecked():
                    y_plot = np.where(y_col > 0, y_col, np.nan)
                    self.plot_widget.setLogMode(y=True)
                else:
                    y_plot = y_col
                    self.plot_widget.setLogMode(y=False)
                self.plot_widget.plot(
                    x_col,
                    y_plot,
                    pen=pg.mkPen(pen_color, width=2),
                    symbol="o",
                    symbolSize=4,
                    symbolBrush=pen_color,
                )
            elif prev.data.ndim == 1:
                self.plot_widget.setLabel("bottom", "Point Index", color=text_color)
                self.plot_widget.setLabel("left", node.name, color=text_color)
                y_plot = prev.data
                if self.chk_log_y.isChecked():
                    y_plot = np.where(y_plot > 0, y_plot, np.nan)
                    self.plot_widget.setLogMode(y=True)
                else:
                    self.plot_widget.setLogMode(y=False)

                self.plot_widget.plot(
                    y_plot,
                    pen=pg.mkPen(pen_color, width=2),
                    symbol="o",
                    symbolSize=4,
                    symbolBrush=pen_color,
                )
            elif prev.data.ndim == 2:
                self.plot_widget.setLogMode(y=False)
                img = pg.ImageItem()
                img_data = prev.data
                if self.chk_log_y.isChecked():
                    img_data = np.log10(np.maximum(img_data, 1.0))
                img.setImage(img_data)
                img.setColorMap(get_safe_colormap("viridis"))
                self.plot_widget.addItem(img)
                self.plot_widget.setLabel("bottom", "X Pixel", color=text_color)
                self.plot_widget.setLabel("left", "Y Pixel", color=text_color)

            apply_plot_theme(self.plot_widget, self.is_dark_mode, font_size_pt=getattr(self, "_plot_font_size", None))

        # Tabular data preview
        if prev.data is not None and prev.data.size > 0:
            trunc_note = self._populate_table_preview(prev.data)
            if trunc_note and not prev.truncated:
                stats_parts.append(trunc_note)
            if self.reader is None and "columns" in attrs:
                col_headers = [c.strip() for c in attrs["columns"].split(",") if c.strip()]
                if len(col_headers) == self.data_table.columnCount():
                    self.data_table.setHorizontalHeaderLabels(col_headers)
        self.lbl_stats.setText("  |  ".join(stats_parts))

    def _on_log_toggled(self) -> None:
        if self._current_node is not None:
            self._display_node(self._current_node)

    def _populate_table_preview(self, data: np.ndarray, max_rows: int = 500, max_cols: int = 30) -> str:
        """Populate spreadsheet table preview with data array; return truncation note if clipped."""
        if data.ndim == 1:
            n_rows = min(len(data), max_rows)
            self.data_table.setRowCount(n_rows)
            self.data_table.setColumnCount(2)
            self.data_table.setHorizontalHeaderLabels(["Index", "Value"])
            for r in range(n_rows):
                self.data_table.setItem(r, 0, QTableWidgetItem(str(r)))
                val = data[r]
                val_str = f"{val:.6g}" if isinstance(val, (int, float, np.floating)) else str(val)
                self.data_table.setItem(r, 1, QTableWidgetItem(val_str))
            if len(data) > max_rows:
                return f"Table showing first {n_rows} of {len(data)} rows"
        elif data.ndim == 2:
            n_rows = min(data.shape[0], max_rows)
            n_cols = min(data.shape[1], max_cols)
            self.data_table.setRowCount(n_rows)
            self.data_table.setColumnCount(n_cols)
            self.data_table.setHorizontalHeaderLabels([f"Col {c}" for c in range(n_cols)])
            for r in range(n_rows):
                for c in range(n_cols):
                    val = data[r, c]
                    val_str = f"{val:.5g}" if isinstance(val, (int, float, np.floating)) else str(val)
                    self.data_table.setItem(r, c, QTableWidgetItem(val_str))
            if data.shape[0] > max_rows or data.shape[1] > max_cols:
                return f"Table showing {n_rows}×{n_cols} of {data.shape[0]}×{data.shape[1]}"
        return ""
