"""UI Themes, safe colormaps, semantic WCAG AA colors, and pyqtgraph styling for pySAview."""

from __future__ import annotations

import re

import numpy as np
import pyqtgraph as pg
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import QWidget

from pySAview.core.paths import resources_dir

RESOURCES_DIR = resources_dir()
CHEVRON_LEFT_LIGHT = (RESOURCES_DIR / "chevron_left.svg").as_posix()
CHEVRON_RIGHT_LIGHT = (RESOURCES_DIR / "chevron_right.svg").as_posix()
CHEVRON_DOWN_LIGHT = (RESOURCES_DIR / "chevron_down.svg").as_posix()
CHEVRON_UP_LIGHT = (RESOURCES_DIR / "chevron_up.svg").as_posix()
CHEVRON_LEFT_DARK = (RESOURCES_DIR / "chevron_left_dark.svg").as_posix()
CHEVRON_RIGHT_DARK = (RESOURCES_DIR / "chevron_right_dark.svg").as_posix()
CHEVRON_DOWN_DARK = (RESOURCES_DIR / "chevron_down_dark.svg").as_posix()
CHEVRON_UP_DARK = (RESOURCES_DIR / "chevron_up_dark.svg").as_posix()
CHECK_SVG = (RESOURCES_DIR / "check.svg").as_posix()

# WCAG 2.2 AA (>= 4.5:1 text contrast on all theme surfaces; >= 3:1 graphical contrast)
SEMANTIC_COLORS_LIGHT: dict[str, str] = {
    "title": "#0369a1",
    "section-title": "#0369a1",
    "accent": "#0369a1",
    "info": "#0369a1",
    "muted": "#475569",
    "warning": "#92400e",
    "error": "#b91c1c",
    "success": "#166534",
    "focus": "#0284c7",
    "overillumination": "#b45309",
}

SEMANTIC_COLORS_DARK: dict[str, str] = {
    "title": "#38bdf8",
    "section-title": "#38bdf8",
    "accent": "#38bdf8",
    "info": "#38bdf8",
    "muted": "#94a3b8",
    "warning": "#fbbf24",
    "error": "#fca5a5",
    "success": "#4ade80",
    "focus": "#38bdf8",
    "overillumination": "#fbbf24",
}


def semantic_colors(is_dark: bool) -> dict[str, str]:
    """Return a copy of the WCAG 2.2 AA semantic color tokens for the requested theme."""
    return dict(SEMANTIC_COLORS_DARK if is_dark else SEMANTIC_COLORS_LIGHT)


def set_semantic_role(widget: QWidget, role: str, *, is_dark: bool | None = None) -> None:
    """Assign a semantic ``role`` dynamic property for theme QSS styling and repolish.

    When ``is_dark`` is provided, also applies a font-size-free color rule so standalone
    widgets without an application stylesheet still render WCAG AA theme colors while
    preserving live QSS font-size scaling.
    """
    widget.setProperty("role", role)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    if is_dark is not None:
        colors = SEMANTIC_COLORS_DARK if is_dark else SEMANTIC_COLORS_LIGHT
        col = colors.get(role)
        if col is not None:
            weight = " font-weight: 700;" if role in ("title", "section-title", "accent") else ""
            widget.setStyleSheet(f"color: {col};{weight}")
    widget.update()


LIGHT_THEME = f"""
QWidget {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    color: #0f172a;
    background-color: #f8fafc;
}}

QMainWindow, QDialog {{
    background-color: #f1f5f9;
}}

/* Semantic WCAG 2.2 AA label roles (font sizes scale via build_theme) */
QLabel[role="title"] {{
    font-weight: 700;
    font-size: 14px;
    color: {SEMANTIC_COLORS_LIGHT["title"]};
}}

QLabel[role="section-title"] {{
    font-weight: 700;
    font-size: 13px;
    color: {SEMANTIC_COLORS_LIGHT["section-title"]};
}}

QLabel[role="accent"] {{
    font-weight: 700;
    color: {SEMANTIC_COLORS_LIGHT["accent"]};
}}

QLabel[role="muted"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_LIGHT["muted"]};
}}

QLabel[role="info"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_LIGHT["info"]};
}}

QLabel[role="warning"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_LIGHT["warning"]};
}}

QLabel[role="error"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_LIGHT["error"]};
}}

QLabel[role="success"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_LIGHT["success"]};
}}

QTabWidget::pane {{
    border: 1px solid #e2e8f0;
    background: #ffffff;
    border-radius: 8px;
}}

QTabBar::tab {{
    background: #e2e8f0;
    color: #334155;
    padding: 9px 18px;
    margin-right: 4px;
    border: 1px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background: #ffffff;
    color: #0369a1;
    border: 1px solid #e2e8f0;
    border-bottom: 2px solid #0284c7;
}}

QTabBar::tab:hover:!selected {{
    background: #f1f5f9;
    color: #0f172a;
}}

QTabBar::tab:focus {{
    border: 2px solid #0284c7;
}}

QTabBar::tab:selected:focus {{
    border: 2px solid #0284c7;
    border-bottom: 2px solid #0369a1;
}}

QTabBar::scroller {{
    width: 44px;
}}

QTabBar QToolButton {{
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    margin: 2px 1px;
    padding: 0px;
}}

QTabBar QToolButton:hover {{
    background-color: #e2e8f0;
    border-color: #94a3b8;
}}

QTabBar QToolButton:focus {{
    border: 2px solid #0284c7;
}}

QTabBar QToolButton:pressed {{
    background-color: #cbd5e1;
}}

QTabBar QToolButton:disabled {{
    background-color: #f8fafc;
    border-color: #e2e8f0;
}}

QTabBar QToolButton::left-arrow {{
    image: url("{CHEVRON_LEFT_LIGHT}");
    width: 12px;
    height: 12px;
}}

QTabBar QToolButton::right-arrow {{
    image: url("{CHEVRON_RIGHT_LIGHT}");
    width: 12px;
    height: 12px;
}}

QHeaderView::section {{
    background-color: #f8fafc;
    color: #475569;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    border: none;
    border-bottom: 1px solid #e2e8f0;
}}

/* Sleek Modern File Hierarchy Tree (IDE-like aesthetic) */
QTreeWidget, QTreeView {{
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    color: #0f172a;
    show-decoration-selected: 1;
    padding: 4px;
}}

QTreeWidget:focus, QTreeView:focus {{
    border: 2px solid #0284c7;
}}

QTreeWidget::item, QTreeView::item {{
    height: 28px;
    padding: 2px 6px;
    border-radius: 4px;
    color: #1e293b;
}}

QTreeWidget::item:hover, QTreeView::item:hover {{
    background-color: #f1f5f9;
}}

QTreeWidget::item:selected, QTreeView::item:selected {{
    background-color: #e0f2fe;
    color: #0369a1;
    font-weight: 600;
}}

/* Sleek chevron branch expanders instead of Windows dropdown arrows */
QTreeView::branch:has-children:!has-siblings:closed,
QTreeView::branch:closed:has-children:has-siblings {{
    border-image: none;
    image: url("{CHEVRON_RIGHT_LIGHT}");
}}

QTreeView::branch:open:has-children:!has-siblings,
QTreeView::branch:open:has-children:has-siblings {{
    border-image: none;
    image: url("{CHEVRON_DOWN_LIGHT}");
}}

QListWidget, QListView {{
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    color: #0f172a;
    padding: 2px;
}}

QListWidget:focus, QListView:focus {{
    border: 2px solid #0284c7;
}}

QTableWidget, QTableView {{
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #0f172a;
    gridline-color: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    selection-background-color: #e0f2fe;
    selection-color: #0369a1;
}}

QTableWidget:focus, QTableView:focus {{
    border: 2px solid #0284c7;
}}

QTableWidget::item, QTableView::item {{
    padding: 6px 10px;
}}

QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 2px solid #0284c7;
    background-color: #ffffff;
}}

QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #e2e8f0;
}}

/* Sleek SpinBox with custom SVG chevron arrows matching ComboBox */
QSpinBox, QDoubleSpinBox {{
    padding-right: 22px;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    height: 14px;
    border-left: 1px solid #cbd5e1;
    border-bottom: 0.5px solid #cbd5e1;
    border-top-right-radius: 6px;
    background: #f8fafc;
}}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {{
    background: #e2e8f0;
}}

QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled {{
    background: #f1f5f9;
    border-left-color: #e2e8f0;
    border-bottom-color: #e2e8f0;
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{CHEVRON_UP_LIGHT}");
    width: 9px;
    height: 9px;
}}

QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 20px;
    height: 14px;
    border-left: 1px solid #cbd5e1;
    border-top: 0.5px solid #cbd5e1;
    border-bottom-right-radius: 6px;
    background: #f8fafc;
}}

QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: #e2e8f0;
}}

QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {{
    background: #f1f5f9;
    border-left-color: #e2e8f0;
    border-top-color: #e2e8f0;
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{CHEVRON_DOWN_LIGHT}");
    width: 9px;
    height: 9px;
}}

/* Sleek ComboBox with custom SVG chevron drop-down arrow */
QComboBox {{
    background-color: #ffffff;
    color: #0f172a;
    border: 1.5px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 28px 5px 10px;
    min-height: 20px;
    font-weight: 500;
}}

QComboBox:hover {{
    border-color: #0284c7;
}}

QComboBox:focus {{
    border: 2px solid #0284c7;
}}

QComboBox:disabled {{
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #e2e8f0;
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}

QComboBox::down-arrow {{
    image: url("{CHEVRON_DOWN_LIGHT}");
    width: 12px;
    height: 12px;
}}

QComboBox QAbstractItemView {{
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    selection-background-color: #e0f2fe;
    selection-color: #0369a1;
    padding: 4px;
}}

QComboBox QAbstractItemView:focus {{
    border: 2px solid #0284c7;
}}

/* High-contrast Tick Boxes */
QCheckBox {{
    spacing: 8px;
    color: #0f172a;
    font-weight: 500;
    border: 1.5px solid transparent;
    border-radius: 4px;
    padding: 1px 2px;
}}

QCheckBox:focus {{
    border: 1.5px solid #0284c7;
}}

QCheckBox:disabled {{
    color: #64748b;
}}

QCheckBox::indicator, QListWidget::indicator, QTreeWidget::indicator {{
    width: 17px;
    height: 17px;
    border: 2px solid #475569;
    border-radius: 4px;
    background-color: #ffffff;
}}

QCheckBox::indicator:hover, QListWidget::indicator:hover, QTreeWidget::indicator:hover {{
    border: 2px solid #0284c7;
    background-color: #f0f9ff;
}}

QCheckBox::indicator:focus {{
    border: 2px solid #0284c7;
}}

QCheckBox::indicator:checked, QListWidget::indicator:checked, QTreeWidget::indicator:checked {{
    border: 2px solid #0284c7;
    background-color: #0284c7;
    image: url("{CHECK_SVG}");
}}

QCheckBox::indicator:checked:hover, QListWidget::indicator:checked:hover, QTreeWidget::indicator:checked:hover {{
    border: 2px solid #0369a1;
    background-color: #0369a1;
}}

QCheckBox::indicator:disabled, QListWidget::indicator:disabled, QTreeWidget::indicator:disabled {{
    border: 2px solid #cbd5e1;
    background-color: #f1f5f9;
}}

QCheckBox::indicator:checked:disabled {{
    border: 2px solid #94a3b8;
    background-color: #94a3b8;
}}

QPushButton {{
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    padding: 7px 14px;
    border-radius: 6px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #f1f5f9;
    border-color: #94a3b8;
}}

QPushButton:focus {{
    border: 2px solid #0284c7;
}}

QPushButton:pressed {{
    background-color: #e2e8f0;
}}

QPushButton:checked {{
    background-color: #e0f2fe;
    color: #0369a1;
    border: 1.5px solid #0284c7;
}}

QPushButton:checked:hover {{
    background-color: #bae6fd;
}}

QPushButton:checked:focus {{
    border: 2px solid #0369a1;
}}

QPushButton:disabled {{
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #e2e8f0;
}}

QPushButton[role="log-toggle"] {{
    background-color: #ffffff;
    color: #334155;
    border: 1.5px solid #cbd5e1;
    border-radius: 6px;
    padding: 2px 10px;
    min-width: 36px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton[role="log-toggle"]:hover {{
    background-color: #f1f5f9;
    color: #0f172a;
    border-color: #94a3b8;
}}

QPushButton[role="log-toggle"]:focus {{
    border: 2px solid #0284c7;
}}

QPushButton[role="log-toggle"]:pressed {{
    background-color: #e2e8f0;
    color: #0f172a;
}}

QPushButton[role="log-toggle"]:checked {{
    background-color: #0369a1;
    color: #ffffff;
    border: 1.5px solid #075985;
}}

QPushButton[role="log-toggle"]:checked:hover {{
    background-color: #075985;
    color: #ffffff;
    border-color: #0c4a6e;
}}

QPushButton[role="log-toggle"]:checked:focus {{
    border: 2px solid #0f172a;
}}

QPushButton[role="log-toggle"]:disabled {{
    background-color: #f1f5f9;
    color: #64748b;
    border-color: #e2e8f0;
}}

QGroupBox {{
    font-weight: 700;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 14px;
    background-color: #ffffff;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #0369a1;
}}

QSlider {{
    border: 1.5px solid transparent;
    border-radius: 4px;
}}

QSlider:focus {{
    border: 1.5px solid #0284c7;
}}

QSlider::groove:horizontal {{
    border: 1px solid #e2e8f0;
    height: 6px;
    background: #e2e8f0;
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: #0284c7;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: #ffffff;
    border: 2px solid #0284c7;
    width: 16px;
    margin-top: -6px;
    margin-bottom: -6px;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: #e0f2fe;
}}

QSlider::handle:horizontal:focus {{
    background: #bae6fd;
    border: 2px solid #0369a1;
}}

QToolBar {{
    background: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    padding: 6px 8px;
    spacing: 8px;
}}

QStatusBar {{
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    color: #475569;
    font-size: 12px;
    padding: 4px 8px;
}}

/* Custom ScrollBars for TreeViews, Tables, and panels */
QScrollBar:vertical {{
    background: #f1f5f9;
    width: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical {{
    background: #cbd5e1;
    min-height: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #94a3b8;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background: #f1f5f9;
    height: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal {{
    background: #cbd5e1;
    min-width: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #94a3b8;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    background: transparent;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}
"""

DARK_THEME = f"""
QWidget {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    color: #f8fafc;
    background-color: #0b1120;
}}

QMainWindow, QDialog {{
    background-color: #0b1120;
}}

/* Semantic WCAG 2.2 AA label roles (font sizes scale via build_theme) */
QLabel[role="title"] {{
    font-weight: 700;
    font-size: 14px;
    color: {SEMANTIC_COLORS_DARK["title"]};
}}

QLabel[role="section-title"] {{
    font-weight: 700;
    font-size: 13px;
    color: {SEMANTIC_COLORS_DARK["section-title"]};
}}

QLabel[role="accent"] {{
    font-weight: 700;
    color: {SEMANTIC_COLORS_DARK["accent"]};
}}

QLabel[role="muted"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_DARK["muted"]};
}}

QLabel[role="info"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_DARK["info"]};
}}

QLabel[role="warning"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_DARK["warning"]};
}}

QLabel[role="error"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_DARK["error"]};
}}

QLabel[role="success"] {{
    font-size: 11px;
    color: {SEMANTIC_COLORS_DARK["success"]};
}}

QTabWidget::pane {{
    border: 1px solid #1e293b;
    background: #0f172a;
    border-radius: 8px;
}}

QTabBar::tab {{
    background: #0f172a;
    color: #cbd5e1;
    padding: 9px 18px;
    margin-right: 4px;
    border: 1px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background: #1e293b;
    color: #38bdf8;
    border: 1px solid #334155;
    border-bottom: 2px solid #38bdf8;
}}

QTabBar::tab:hover:!selected {{
    background: #1e293b;
    color: #f1f5f9;
}}

QTabBar::tab:focus {{
    border: 2px solid #38bdf8;
}}

QTabBar::tab:selected:focus {{
    border: 2px solid #38bdf8;
    border-bottom: 2px solid #7dd3fc;
}}

QTabBar::scroller {{
    width: 44px;
}}

QTabBar QToolButton {{
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    margin: 2px 1px;
    padding: 0px;
}}

QTabBar QToolButton:hover {{
    background-color: #1e293b;
    border-color: #475569;
}}

QTabBar QToolButton:focus {{
    border: 2px solid #38bdf8;
}}

QTabBar QToolButton:pressed {{
    background-color: #334155;
}}

QTabBar QToolButton:disabled {{
    background-color: #0b1120;
    border-color: #1e293b;
}}

QTabBar QToolButton::left-arrow {{
    image: url("{CHEVRON_LEFT_DARK}");
    width: 12px;
    height: 12px;
}}

QTabBar QToolButton::right-arrow {{
    image: url("{CHEVRON_RIGHT_DARK}");
    width: 12px;
    height: 12px;
}}

QHeaderView::section {{
    background-color: #0f172a;
    color: #cbd5e1;
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    border: none;
    border-bottom: 1px solid #1e293b;
}}

/* Sleek Modern File Hierarchy Tree (Dark Mode) */
QTreeWidget, QTreeView {{
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    color: #f8fafc;
    show-decoration-selected: 1;
    padding: 4px;
}}

QTreeWidget:focus, QTreeView:focus {{
    border: 2px solid #38bdf8;
}}

QTreeWidget::item, QTreeView::item {{
    height: 28px;
    padding: 2px 6px;
    border-radius: 4px;
    color: #f1f5f9;
}}

QTreeWidget::item:hover, QTreeView::item:hover {{
    background-color: #1e293b;
}}

QTreeWidget::item:selected, QTreeView::item:selected {{
    background-color: #0c4a6e;
    color: #7dd3fc;
    font-weight: 600;
}}

/* Sleek chevron branch expanders in Dark Mode */
QTreeView::branch:has-children:!has-siblings:closed,
QTreeView::branch:closed:has-children:has-siblings {{
    border-image: none;
    image: url("{CHEVRON_RIGHT_DARK}");
}}

QTreeView::branch:open:has-children:!has-siblings,
QTreeView::branch:open:has-children:has-siblings {{
    border-image: none;
    image: url("{CHEVRON_DOWN_DARK}");
}}

QListWidget, QListView {{
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 8px;
    color: #f8fafc;
    padding: 2px;
}}

QListWidget:focus, QListView:focus {{
    border: 2px solid #38bdf8;
}}

QTableWidget, QTableView {{
    background-color: #0f172a;
    alternate-background-color: #0b1120;
    color: #f8fafc;
    gridline-color: #1e293b;
    border: 1px solid #1e293b;
    border-radius: 8px;
    selection-background-color: #0c4a6e;
    selection-color: #7dd3fc;
}}

QTableWidget:focus, QTableView:focus {{
    border: 2px solid #38bdf8;
}}

QTableWidget::item, QTableView::item {{
    padding: 6px 10px;
}}

QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 2px solid #38bdf8;
}}

QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: #0b1120;
    color: #64748b;
    border-color: #1e293b;
}}

/* Sleek SpinBox with custom SVG chevron arrows matching ComboBox in Dark Theme */
QSpinBox, QDoubleSpinBox {{
    padding-right: 22px;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 20px;
    height: 14px;
    border-left: 1px solid #475569;
    border-bottom: 0.5px solid #475569;
    border-top-right-radius: 6px;
    background: #1e293b;
}}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {{
    background: #334155;
}}

QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled {{
    background: #0f172a;
    border-left-color: #1e293b;
    border-bottom-color: #1e293b;
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{CHEVRON_UP_DARK}");
    width: 9px;
    height: 9px;
}}

QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 20px;
    height: 14px;
    border-left: 1px solid #475569;
    border-top: 0.5px solid #475569;
    border-bottom-right-radius: 6px;
    background: #1e293b;
}}

QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: #334155;
}}

QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {{
    background: #0f172a;
    border-left-color: #1e293b;
    border-top-color: #1e293b;
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{CHEVRON_DOWN_DARK}");
    width: 9px;
    height: 9px;
}}

/* Sleek ComboBox with custom SVG chevron drop-down arrow in Dark Theme */
QComboBox {{
    background-color: #0f172a;
    color: #f8fafc;
    border: 1.5px solid #475569;
    border-radius: 6px;
    padding: 5px 28px 5px 10px;
    min-height: 20px;
    font-weight: 500;
}}

QComboBox:hover {{
    border-color: #38bdf8;
}}

QComboBox:focus {{
    border: 2px solid #38bdf8;
}}

QComboBox:disabled {{
    background-color: #0b1120;
    color: #64748b;
    border-color: #1e293b;
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}

QComboBox::down-arrow {{
    image: url("{CHEVRON_DOWN_DARK}");
    width: 12px;
    height: 12px;
}}

QComboBox QAbstractItemView {{
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    selection-background-color: #0c4a6e;
    selection-color: #7dd3fc;
    padding: 4px;
}}

QComboBox QAbstractItemView:focus {{
    border: 2px solid #38bdf8;
}}

/* High-contrast Tick Boxes in Dark Theme */
QCheckBox {{
    spacing: 8px;
    color: #f1f5f9;
    font-weight: 500;
    border: 1.5px solid transparent;
    border-radius: 4px;
    padding: 1px 2px;
}}

QCheckBox:focus {{
    border: 1.5px solid #38bdf8;
}}

QCheckBox:disabled {{
    color: #64748b;
}}

QCheckBox::indicator, QListWidget::indicator, QTreeWidget::indicator {{
    width: 17px;
    height: 17px;
    border: 2px solid #94a3b8;
    border-radius: 4px;
    background-color: #0f172a;
}}

QCheckBox::indicator:hover, QListWidget::indicator:hover, QTreeWidget::indicator:hover {{
    border: 2px solid #38bdf8;
    background-color: #1e293b;
}}

QCheckBox::indicator:focus {{
    border: 2px solid #38bdf8;
}}

QCheckBox::indicator:checked, QListWidget::indicator:checked, QTreeWidget::indicator:checked {{
    border: 2px solid #38bdf8;
    background-color: #0284c7;
    image: url("{CHECK_SVG}");
}}

QCheckBox::indicator:checked:hover, QListWidget::indicator:checked:hover, QTreeWidget::indicator:checked:hover {{
    border: 2px solid #0369a1;
    background-color: #0369a1;
}}

QCheckBox::indicator:disabled, QListWidget::indicator:disabled, QTreeWidget::indicator:disabled {{
    border: 2px solid #334155;
    background-color: #0b1120;
}}

QCheckBox::indicator:checked:disabled {{
    border: 2px solid #475569;
    background-color: #334155;
}}

QPushButton {{
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    padding: 7px 14px;
    border-radius: 6px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #334155;
    border-color: #475569;
}}

QPushButton:focus {{
    border: 2px solid #38bdf8;
}}

QPushButton:pressed {{
    background-color: #475569;
}}

QPushButton:checked {{
    background-color: #0c4a6e;
    color: #38bdf8;
    border: 1.5px solid #38bdf8;
}}

QPushButton:checked:hover {{
    background-color: #075985;
}}

QPushButton:checked:focus {{
    border: 2px solid #7dd3fc;
}}

QPushButton:disabled {{
    background-color: #0f172a;
    color: #64748b;
    border-color: #1e293b;
}}

QPushButton[role="log-toggle"] {{
    background-color: #1e293b;
    color: #cbd5e1;
    border: 1.5px solid #475569;
    border-radius: 6px;
    padding: 2px 10px;
    min-width: 36px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton[role="log-toggle"]:hover {{
    background-color: #334155;
    color: #f8fafc;
    border-color: #64748b;
}}

QPushButton[role="log-toggle"]:focus {{
    border: 2px solid #38bdf8;
}}

QPushButton[role="log-toggle"]:pressed {{
    background-color: #475569;
    color: #ffffff;
}}

QPushButton[role="log-toggle"]:checked {{
    background-color: #0369a1;
    color: #ffffff;
    border: 1.5px solid #38bdf8;
}}

QPushButton[role="log-toggle"]:checked:hover {{
    background-color: #0284c7;
    color: #ffffff;
    border-color: #7dd3fc;
}}

QPushButton[role="log-toggle"]:checked:focus {{
    border: 2px solid #f8fafc;
}}

QPushButton[role="log-toggle"]:disabled {{
    background-color: #0f172a;
    color: #64748b;
    border-color: #1e293b;
}}

QGroupBox {{
    font-weight: 700;
    border: 1px solid #1e293b;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 14px;
    background-color: #0f172a;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: #38bdf8;
}}

QSlider {{
    border: 1.5px solid transparent;
    border-radius: 4px;
}}

QSlider:focus {{
    border: 1.5px solid #38bdf8;
}}

QSlider::groove:horizontal {{
    border: 1px solid #1e293b;
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: #0284c7;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: #f8fafc;
    border: 2px solid #38bdf8;
    width: 16px;
    margin-top: -6px;
    margin-bottom: -6px;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: #e0f2fe;
}}

QSlider::handle:horizontal:focus {{
    background: #bae6fd;
    border: 2px solid #7dd3fc;
}}

QToolBar {{
    background: #0f172a;
    border-bottom: 1px solid #1e293b;
    padding: 6px 8px;
    spacing: 8px;
}}

QStatusBar {{
    background: #0b1120;
    border-top: 1px solid #1e293b;
    color: #94a3b8;
    font-size: 12px;
    padding: 4px 8px;
}}

/* Custom ScrollBars for TreeViews, Tables, and panels in Dark Mode */
QScrollBar:vertical {{
    background: #0f172a;
    width: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical {{
    background: #334155;
    min-height: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #475569;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background: #0f172a;
    height: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal {{
    background: #334155;
    min-width: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #475569;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    background: transparent;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}
"""


DEFAULT_UI_FONT_SIZE: int = 13
MIN_UI_FONT_SIZE: int = 9
MAX_UI_FONT_SIZE: int = 24
DEFAULT_PLOT_FONT_SIZE: int = 11


_SCALE_TOKEN_RE = re.compile(
    r"(?<!-)\b(?:font-size: (?:14|13|12|11)px|min-height: 20px|height: (?:28|14)px);"
)


def build_theme(is_dark: bool, font_size_px: int = DEFAULT_UI_FONT_SIZE) -> str:
    """Return the Light or Dark Qt stylesheet scaled around ``font_size_px``."""
    base = max(MIN_UI_FONT_SIZE, min(MAX_UI_FONT_SIZE, int(round(font_size_px))))
    qss = DARK_THEME if is_dark else LIGHT_THEME
    if base == DEFAULT_UI_FONT_SIZE:
        return qss
    title = max(10, base + 1)
    small = max(8, base - 2)
    status = max(9, base - 1)
    row_h = max(22, int(round(base * 2.15)))
    combo_min_h = max(16, int(round(base * 1.54)))
    spin_btn_h = max(12, int(round(6 + 0.65 * base)))
    replacements = {
        "font-size: 14px;": f"font-size: {title}px;",
        "font-size: 13px;": f"font-size: {base}px;",
        "font-size: 12px;": f"font-size: {status}px;",
        "font-size: 11px;": f"font-size: {small}px;",
        "height: 28px;": f"height: {row_h}px;",
        "min-height: 20px;": f"min-height: {combo_min_h}px;",
        "height: 14px;": f"height: {spin_btn_h}px;",
    }
    return _SCALE_TOKEN_RE.sub(lambda m: replacements[m.group(0)], qss)


def get_safe_colormap(name: str) -> pg.ColorMap:
    """Return a valid pyqtgraph ColorMap, supporting 'turbo', 'viridis', 'inferno', 'plasma', and custom 'gray'.

    Guarantees no FileNotFoundError or crashing when 'gray' is chosen.
    """
    name_l = name.strip().lower()
    if name_l in ("gray", "grey", "grayscale"):
        pos = np.array([0.0, 1.0])
        color = np.array([[0, 0, 0, 255], [255, 255, 255, 255]], dtype=np.ubyte)
        return pg.ColorMap(pos=pos, color=color)

    try:
        return pg.colormap.get(name_l)
    except Exception:
        return pg.colormap.get("turbo")


def apply_plot_font_size(plot_widget: pg.PlotWidget, is_dark: bool, font_size_pt: float) -> None:
    """Apply consistent tick and axis-label font size to a pyqtgraph PlotWidget."""
    size = max(6.0, min(32.0, float(font_size_pt)))
    text_color = "#f1f5f9" if is_dark else "#0f172a"
    font = QFont()
    font.setPointSizeF(size)
    plot_item = plot_widget.getPlotItem()
    for ax_name in ("left", "bottom", "right", "top"):
        ax = plot_item.getAxis(ax_name)
        if ax is None:
            continue
        ax.setTickFont(font)
        if hasattr(ax, "labelText") and ax.labelText:
            units = getattr(ax, "labelUnits", None) or ""
            ax.setLabel(ax.labelText, units=units, color=text_color, **{"font-size": f"{size:g}pt"})
        ax.picture = None
        ax.update()


def apply_plot_theme(
    plot_widget: pg.PlotWidget,
    is_dark: bool,
    font_size_pt: float | None = None,
) -> None:
    """Style pyqtgraph PlotWidget canvas, axes, grid, and legend for light or dark mode.

    Includes a closed border box on top and right side for consistency without tick labels,
    and ensures scientific units (e.g. Q in 1/Å) do not get auto-prefixed with milli (m1/Å).
    """
    bg_color = "#0b1120" if is_dark else "#ffffff"
    text_color = "#f1f5f9" if is_dark else "#0f172a"
    axis_color = "#94a3b8" if is_dark else "#64748b"
    grid_alpha = 0.22 if is_dark else 0.3

    plot_widget.setBackground(bg_color)
    plot_item = plot_widget.getPlotItem()

    # Enable top and right border axes for a consistent closed frame without tick labels
    plot_item.showAxis("top", show=True)
    plot_item.showAxis("right", show=True)
    top_ax = plot_item.getAxis("top")
    if top_ax is not None:
        top_ax.setStyle(showValues=False)
    right_ax = plot_item.getAxis("right")
    if right_ax is not None:
        right_ax.setStyle(showValues=False)

    tick_font: QFont | None = None
    label_style: dict[str, str] = {}
    if font_size_pt is not None and np.isfinite(font_size_pt) and float(font_size_pt) > 0:
        size = max(6.0, min(32.0, float(font_size_pt)))
        tick_font = QFont()
        tick_font.setPointSizeF(size)
        label_style = {"font-size": f"{size:g}pt"}

    for ax_name in ("left", "bottom", "right", "top"):
        ax = plot_item.getAxis(ax_name)
        if ax is not None:
            ax.setPen(pg.mkPen(axis_color, width=1))
            ax.setTextPen(pg.mkPen(axis_color))
            if tick_font is not None:
                ax.setTickFont(tick_font)
            # Never prepend milli or SI prefixes to Q or other custom units
            ax.enableAutoSIPrefix(False)
            if hasattr(ax, "labelText") and ax.labelText:
                units = getattr(ax, "labelUnits", None) or ""
                ax.setLabel(ax.labelText, units=units, color=text_color, **label_style)
            # Disabling prefixes does not clear a previously computed scale
            # in every pyqtgraph version, especially after a theme/log change.
            if hasattr(ax, "setSIPrefixEnableRanges"):
                ax.setSIPrefixEnableRanges(())
            ax.autoSIPrefixScale = 1.0
            ax.labelUnitPrefix = ""
            ax._updateLabel()
            ax.picture = None
            ax.update()
    plot_item.showGrid(x=True, y=True, alpha=grid_alpha)

    # Restyle any ColorBarItem embedded in this PlotItem (Detector Image / 2D Map)
    # so live dark/light switching and light-background PNG/SVG exports stay legible.
    seen_cb: set[int] = set()
    cb_candidates = list(plot_item.childItems())
    layout = getattr(plot_item, "layout", None)
    if layout is not None and hasattr(layout, "count"):
        for idx in range(layout.count()):
            item = layout.itemAt(idx)
            if item is not None:
                cb_candidates.append(item)
    for child in cb_candidates:
        if isinstance(child, pg.ColorBarItem) and id(child) not in seen_cb:
            seen_cb.add(id(child))
            cb_axis = getattr(child, "axis", None)
            if cb_axis is not None:
                cb_axis.setPen(pg.mkPen(axis_color, width=1))
                cb_axis.setTextPen(pg.mkPen(axis_color))
                if tick_font is not None:
                    cb_axis.setTickFont(tick_font)
                cb_axis.enableAutoSIPrefix(False)
                if hasattr(cb_axis, "labelText") and cb_axis.labelText:
                    cb_units = getattr(cb_axis, "labelUnits", None) or ""
                    cb_axis.setLabel(cb_axis.labelText, units=cb_units, color=text_color, **label_style)
                cb_axis.picture = None
                cb_axis.update()

    if plot_item.legend is not None:
        plot_item.legend.setLabelTextColor(text_color)
        # PyQtGraph 0.14.0 setLabelTextColor mutates label opts without regenerating HTML;
        # force each LabelItem to re-render its HTML with the new text color.
        for _sample, lbl in getattr(plot_item.legend, "items", ()):
            lbl.setText(lbl.text)
        legend_bg = QColor(11, 17, 32, 220) if is_dark else QColor(255, 255, 255, 220)
        plot_item.legend.setBrush(pg.mkBrush(legend_bg))
        plot_item.legend.setPen(pg.mkPen(axis_color, width=1))
        plot_item.legend.updateSize()
