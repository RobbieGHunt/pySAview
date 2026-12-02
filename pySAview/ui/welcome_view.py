"""Empty-state welcome screen displayed when no scans are loaded."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pySAview.core.source_safety import is_session_extension
from pySAview.ui import icons
from pySAview.ui.theme import semantic_colors, set_semantic_role


class WelcomeView(QWidget):
    """Friendly, theme-aware landing card shown when no files are loaded."""

    open_files_requested = pyqtSignal()
    set_import_folder_requested = pyqtSignal()
    open_session_requested = pyqtSignal()
    open_examples_requested = pyqtSignal()
    open_recent_requested = pyqtSignal(str)
    quick_guide_requested = pyqtSignal()
    shortcuts_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_dark_mode = False
        self._recent_paths: list[str] = []
        self._recent_buttons: list[tuple[QPushButton, str, bool]] = []
        self._init_ui()
        self.set_theme(False)

    def _init_ui(self) -> None:
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumSize(0, 0)
        scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        outer.addWidget(scroll, 1)

        canvas = QWidget()
        canvas.setMinimumSize(0, 0)
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(20, 20, 20, 20)
        canvas_layout.setSpacing(0)
        canvas_layout.addStretch(1)

        center_row = QHBoxLayout()
        center_row.addStretch(1)

        self.card = QFrame()
        self.card.setObjectName("welcomeCard")
        self.card.setMaximumWidth(680)
        self.card.setMinimumSize(0, 0)
        self.card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(24, 24, 24, 20)
        card_layout.setSpacing(12)

        # Header
        self.lbl_title = QLabel("pySAview")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setWordWrap(True)
        card_layout.addWidget(self.lbl_title)

        self.lbl_subtitle = QLabel(
            "ILL SuperADAM Neutron Reflectometry Viewer & pySAred 1.5.3 Reduction Suite"
        )
        self.lbl_subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_subtitle.setWordWrap(True)
        card_layout.addWidget(self.lbl_subtitle)

        self.lbl_safety = QLabel(
            "Read-only safety: original .nxs and .dat measurement files are never modified."
        )
        self.lbl_safety.setObjectName("welcomeSafetyBadge")
        self.lbl_safety.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_safety.setWordWrap(True)
        card_layout.addWidget(self.lbl_safety)

        # 2x2 Primary Action Cards
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        self.btn_open = self._make_action_button(
            "Open / Add File(s)…\n.nxs, pySAred .dat / summary  (Ctrl+O)",
            "Open or add scan files",
            "Open NeXus (.nxs) or pySAred reduced (.dat / summary .txt) files",
            self.open_files_requested.emit,
        )
        self.btn_folder = self._make_action_button(
            "Set Import Folder…\nLive beamtime refresh  (Ctrl+Shift+I)",
            "Set import folder",
            "Watch a beamtime directory and import all supported scan files with incremental refresh",
            self.set_import_folder_requested.emit,
        )
        self.btn_session = self._make_action_button(
            "Open Session…\nSelf-contained .pysaview.h5  (Ctrl+Shift+O)",
            "Open saved session",
            "Restore a saved .pysaview.h5 workspace with embedded scans, ROIs, and reduction settings",
            self.open_session_requested.emit,
        )
        self.btn_examples = self._make_action_button(
            "Load Example Scans\nBundled 5572 & 5594 PNR  (Ctrl+E)",
            "Load bundled example scans",
            "Load bundled SuperADAM example scans 005572.nxs and 005594.nxs",
            self.open_examples_requested.emit,
        )

        grid.addWidget(self.btn_open, 0, 0)
        grid.addWidget(self.btn_folder, 0, 1)
        grid.addWidget(self.btn_session, 1, 0)
        grid.addWidget(self.btn_examples, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        card_layout.addLayout(grid)

        # Recent Files & Sessions (hidden when empty)
        self.recent_frame = QFrame()
        self.recent_frame.setObjectName("welcomeRecentFrame")
        recent_layout = QVBoxLayout(self.recent_frame)
        recent_layout.setContentsMargins(10, 8, 10, 8)
        recent_layout.setSpacing(4)

        self.lbl_recent_hdr = QLabel("Recent Files & Sessions")
        recent_layout.addWidget(self.lbl_recent_hdr)

        self.recent_list_layout = QVBoxLayout()
        self.recent_list_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_list_layout.setSpacing(3)
        recent_layout.addLayout(self.recent_list_layout)

        self.recent_frame.setVisible(False)
        card_layout.addWidget(self.recent_frame)

        # Footer
        footer_row = QHBoxLayout()
        footer_row.setSpacing(8)
        self.lbl_drop_hint = QLabel("Drag & drop .nxs, .dat, or .pysaview.h5 files anywhere to open.")
        self.lbl_drop_hint.setWordWrap(True)
        self.lbl_drop_hint.setMinimumWidth(0)
        footer_row.addWidget(self.lbl_drop_hint, 1)

        self.btn_quick_guide = QPushButton("Quick Guide (F1)")
        self.btn_quick_guide.setAccessibleName("Open Quick Guide")
        self.btn_quick_guide.setToolTip("Open the 1-page pySAview Quick Guide (F1)")
        self.btn_quick_guide.clicked.connect(self.quick_guide_requested.emit)
        footer_row.addWidget(self.btn_quick_guide)

        self.btn_shortcuts = QPushButton("Shortcuts (F2)")
        self.btn_shortcuts.setAccessibleName("Open Keyboard Shortcuts")
        self.btn_shortcuts.setToolTip("View keyboard and PyQtGraph plot shortcuts (F2)")
        self.btn_shortcuts.clicked.connect(self.shortcuts_requested.emit)
        footer_row.addWidget(self.btn_shortcuts)
        card_layout.addLayout(footer_row)

        center_row.addWidget(self.card, 1)
        center_row.addStretch(1)
        canvas_layout.addLayout(center_row)
        canvas_layout.addStretch(1)

        scroll.setWidget(canvas)

    def _make_action_button(
        self,
        text: str,
        accessible_name: str,
        tooltip: str,
        slot,
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("welcomeActionBtn")
        btn.setIconSize(QSize(22, 22))
        btn.setMinimumHeight(56)
        btn.setMinimumWidth(0)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        btn.setAccessibleName(accessible_name)
        btn.setToolTip(tooltip)
        btn.clicked.connect(slot)
        return btn

    def set_recent_paths(self, paths: Sequence[str], max_items: int = 5) -> None:
        """Populate the clickable Recent Files & Sessions list (hidden when empty)."""
        self._recent_paths = [str(p) for p in paths if str(p).strip()][:max_items]
        while self.recent_list_layout.count():
            item = self.recent_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._recent_buttons.clear()

        if not self._recent_paths:
            self.recent_frame.setVisible(False)
            return

        for p_str in self._recent_paths:
            p = Path(p_str)
            is_sess = is_session_extension(p)
            parent_hint = p.parent.name
            label = f"{p.name}  —  {parent_hint}" if parent_hint else p.name
            if is_sess:
                label += "  [Session]"
            btn = QPushButton(label)
            btn.setObjectName("welcomeRecentBtn")
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setIcon(icons.get_icon("layers" if is_sess else "file_plus", is_dark=self.is_dark_mode, size=16))
            btn.setIconSize(QSize(16, 16))
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setToolTip(p_str)
            btn.setAccessibleName(f"Open recent {'session' if is_sess else 'file'} {p.name}")
            btn.clicked.connect(lambda _checked=False, target=p_str: self.open_recent_requested.emit(target))
            self.recent_list_layout.addWidget(btn)
            self._recent_buttons.append((btn, p_str, is_sess))

        self.recent_frame.setVisible(True)
        self._apply_recent_button_styles()

    def _apply_recent_button_styles(self) -> None:
        if self.is_dark_mode:
            style = (
                "QPushButton#welcomeRecentBtn {"
                " text-align: left;"
                " padding: 4px 8px;"
                " border: 1px solid transparent;"
                " border-radius: 5px;"
                " background-color: transparent;"
                " color: #e2e8f0;"
                "}"
                "QPushButton#welcomeRecentBtn:hover {"
                " background-color: #1e293b;"
                " border-color: #334155;"
                "}"
                "QPushButton#welcomeRecentBtn:focus {"
                " border: 2px solid #38bdf8;"
                "}"
            )
        else:
            style = (
                "QPushButton#welcomeRecentBtn {"
                " text-align: left;"
                " padding: 4px 8px;"
                " border: 1px solid transparent;"
                " border-radius: 5px;"
                " background-color: transparent;"
                " color: #1e293b;"
                "}"
                "QPushButton#welcomeRecentBtn:hover {"
                " background-color: #f1f5f9;"
                " border-color: #cbd5e1;"
                "}"
                "QPushButton#welcomeRecentBtn:focus {"
                " border: 2px solid #0284c7;"
                "}"
            )
        for btn, _path, is_sess in self._recent_buttons:
            btn.setStyleSheet(style)
            btn.setIcon(icons.get_icon("layers" if is_sess else "file_plus", is_dark=self.is_dark_mode, size=16))

    def set_theme(self, is_dark: bool) -> None:
        """Apply theme-aware card styling, semantic text roles, and Lucide icons."""
        self.is_dark_mode = bool(is_dark)
        colors = semantic_colors(self.is_dark_mode)

        set_semantic_role(self.lbl_title, "title", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_subtitle, "muted", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_safety, "info", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_recent_hdr, "section-title", is_dark=self.is_dark_mode)
        set_semantic_role(self.lbl_drop_hint, "muted", is_dark=self.is_dark_mode)

        self.btn_open.setIcon(icons.get_icon("file_plus", is_dark=self.is_dark_mode, size=22))
        self.btn_folder.setIcon(icons.get_icon("folder", is_dark=self.is_dark_mode, size=22))
        self.btn_session.setIcon(icons.get_icon("layers", is_dark=self.is_dark_mode, size=22))
        self.btn_examples.setIcon(icons.get_icon("sparkles", is_dark=self.is_dark_mode, size=22))
        self.btn_quick_guide.setIcon(icons.get_icon("info", is_dark=self.is_dark_mode, size=16))
        self.btn_shortcuts.setIcon(icons.get_icon("sliders", is_dark=self.is_dark_mode, size=16))

        if self.is_dark_mode:
            self.card.setStyleSheet(
                "QFrame#welcomeCard {"
                " background-color: #0f172a;"
                " border: 1px solid #334155;"
                " border-radius: 10px;"
                "}"
                "QLabel#welcomeSafetyBadge {"
                f" color: {colors['info']};"
                " background-color: #1e293b;"
                " border: 1px solid #334155;"
                " border-radius: 6px;"
                " padding: 6px 10px;"
                "}"
                "QFrame#welcomeRecentFrame {"
                " background-color: #0b1120;"
                " border: 1px solid #1e293b;"
                " border-radius: 8px;"
                "}"
                "QPushButton#welcomeActionBtn {"
                " text-align: left;"
                " padding: 10px 12px;"
                " background-color: #1e293b;"
                " color: #f1f5f9;"
                " border: 1px solid #475569;"
                " border-radius: 8px;"
                " font-weight: 600;"
                "}"
                "QPushButton#welcomeActionBtn:hover {"
                " background-color: #334155;"
                " border-color: #38bdf8;"
                "}"
                "QPushButton#welcomeActionBtn:focus {"
                " border: 2px solid #38bdf8;"
                "}"
            )
        else:
            self.card.setStyleSheet(
                "QFrame#welcomeCard {"
                " background-color: #ffffff;"
                " border: 1px solid #cbd5e1;"
                " border-radius: 10px;"
                "}"
                "QLabel#welcomeSafetyBadge {"
                f" color: {colors['info']};"
                " background-color: #f0f9ff;"
                " border: 1px solid #bae6fd;"
                " border-radius: 6px;"
                " padding: 6px 10px;"
                "}"
                "QFrame#welcomeRecentFrame {"
                " background-color: #f8fafc;"
                " border: 1px solid #e2e8f0;"
                " border-radius: 8px;"
                "}"
                "QPushButton#welcomeActionBtn {"
                " text-align: left;"
                " padding: 10px 12px;"
                " background-color: #f8fafc;"
                " color: #0f172a;"
                " border: 1px solid #cbd5e1;"
                " border-radius: 8px;"
                " font-weight: 600;"
                "}"
                "QPushButton#welcomeActionBtn:hover {"
                " background-color: #f0f9ff;"
                " border-color: #0284c7;"
                "}"
                "QPushButton#welcomeActionBtn:focus {"
                " border: 2px solid #0284c7;"
                "}"
            )
        self._apply_recent_button_styles()
