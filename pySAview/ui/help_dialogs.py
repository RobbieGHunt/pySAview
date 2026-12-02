"""Concise in-app help dialogs: Quick Guide (F1), Keyboard Shortcuts, and About."""

from __future__ import annotations

from importlib import metadata as importlib_metadata

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from pySAview.ui.theme import semantic_colors, set_semantic_role

REPO_URL = "https://github.com/RobbieGHunt/pySAview"
DOCS_BASE_URL = f"{REPO_URL}/blob/main/docs"


def get_app_version() -> str:
    """Return the installed ``pysaview`` package version (falling back to ``pySAview.__version__``)."""
    try:
        return importlib_metadata.version("pysaview")
    except Exception:
        from pySAview import __version__

        return __version__


def _quick_guide_html(is_dark: bool) -> str:
    colors = semantic_colors(is_dark)
    accent = colors["title"]
    muted = colors["muted"]
    card_bg = "#0f172a" if is_dark else "#ffffff"
    card_border = "#334155" if is_dark else "#cbd5e1"
    note_bg = "#1e293b" if is_dark else "#f1f5f9"
    text_col = "#f8fafc" if is_dark else "#0f172a"
    code_bg = "#1e293b" if is_dark else "#e2e8f0"

    return f"""
    <html>
    <head>
      <style>
        body {{ color: {text_col}; margin: 4px 10px 4px 6px; line-height: 1.32; }}
        h2 {{ color: {accent}; margin: 2px 0 6px 0; }}
        h3 {{ color: {accent}; margin: 8px 0 2px 0; }}
        p {{ margin: 3px 0; }}
        ol, ul {{ margin: 3px 0 5px 18px; padding: 0; }}
        li {{ margin: 2px 0; }}
        code {{
          font-family: Consolas, "Cascadia Mono", "Courier New", monospace;
          background-color: {code_bg};
          padding: 1px 4px;
          border-radius: 3px;
        }}
        a {{ color: {accent}; text-decoration: none; }}
        .card {{
          background-color: {card_bg};
          border: 1px solid {card_border};
          border-radius: 6px;
          padding: 6px 8px;
          margin: 5px 0;
        }}
        .note {{
          background-color: {note_bg};
          border: 1px solid {card_border};
          border-radius: 6px;
          padding: 6px 8px;
          margin-top: 8px;
        }}
        .muted {{ color: {muted}; }}
      </style>
    </head>
    <body>
      <h2>pySAview Quick Guide — How to Get Each Plot</h2>
      <p class="muted">Original measurement files (<code>.nxs</code>, <code>.dat</code>, <code>.txt</code>) are strictly read-only. ROIs, reduction settings, and angle calibrations stay per scan in memory.</p>

      <div class="card">
        <h3>1. 1D Reflectivity Curve (θ or Q)</h3>
        <p>Open <code>.nxs</code> scans (<code>Ctrl+O</code>, drag-and-drop, or <code>Ctrl+E</code> for bundled examples), switch to <b>Scan Charts</b> (<code>Ctrl+2</code>), choose <b>X:</b> <code>Q</code> or <code>th</code>, <b>Y:</b> <code>ROI_Counts</code>, <b>Normalization:</b> <code>Counts / Monitor1</code>, and confirm <code>λ</code>. Use <code>Q</code> to toggle θ/Q, <code>L</code> for Log Y, and <code>F</code> to fit axes.</p>
      </div>

      <div class="card">
        <h3>2. Multi-Scan &amp; Pre-Reduced pySAred <code>.dat</code> Comparison</h3>
        <p>Use <b>Open / Add File(s)…</b> (<code>Ctrl+O</code>) to append scans or <b>Set Import Folder…</b> (<code>Ctrl+Shift+I</code>, <code>Shift+F5</code>) for live beamtime refresh. Pre-reduced pySAred <code>.dat</code> / summary files plot as-is alongside raw scans. Pure unpolarized NR scans are auto-detected. Toggle overlays in <b>Loaded Scans</b> and use <b>Chart Display Options</b> (<code>Auto | NR | 2 | 4 | All</code> channel filter, spin symbols, colormaps, safe shades <code>0.35–0.90</code>, and display-only <b>Waterfall</b>).</p>
      </div>

      <div class="card">
        <h3>3. Detector Frames &amp; Signal / Background ROIs</h3>
        <p>Open <b>Detector Image</b> (<code>Ctrl+3</code>) and step frames with <code>←</code>/<code>→</code> (tick <b>Lock Levels</b> to keep a steady color scale). Drag the yellow <b>Signal ROI</b> (or click <b>Auto-Fit ROI</b>) and click <b>Apply ROI</b> to integrate the detector stack. Tick <b>Background ROI</b> (dashed cyan, resizable with auto area scaling <code>k = A_sig/A_bkg</code>) for live background subtraction.</p>
      </div>

      <div class="card">
        <h3>4. pySAred 1.5.3 Reduction &amp; <code>.dat</code> Export</h3>
        <p>In <b>Scan Charts ▸ Reduction</b> (applies to the active scan), configure BKG skip <code>Qz</code>, sample curvature <code>γ</code>, <code>θ₀</code> offset, <b>Overillumination</b> (sample length <code>L</code>), <b>Scale factor</b> (or <b>Auto Plateau → 1</b>), resolution mode, and endpoint trimming. Reuse via <b>Copy Settings to Checked Scans</b>; export via <b>Export pySAred .dat…</b> or TSV (<code>Ctrl+Shift+E</code>).</p>
      </div>

      <div class="card">
        <h3>5. 2D Off-Specular Maps &amp; Curvature</h3>
        <p>Open <b>2D Map</b> (<code>Ctrl+4</code>), pick Y integration, normalization, spin/sum/asymmetry, and axes (<code>Pixel vs θ</code>, <code>α_i vs α_f</code>, <code>Qx vs Qz</code>). Review <b>Transmitted-beam fit</b> (or switch to <b>pySAred geometry</b>), enable display-only <b>Smooth</b> if desired, tune <b>Sample curvature</b> with <b>ROI-summed profile</b>, and extract or export 1D cuts.</p>
      </div>

      <div class="note">
        <p><b>Self-Contained Sessions (<code>.pysaview.h5</code>):</b> Save (<code>Ctrl+S</code>) or Open (<code>Ctrl+Shift+O</code>) bundles raw NeXus trees, pre-reduced <code>.dat</code> channels, per-scan ROIs, reduction parameters, angle calibrations, and view settings into one portable file that reloads without external data.</p>
        <p><b>SuperADAM Flipper Convention:</b> <code>Flipper1</code>: <code>0 = ON = d</code> (<code>dd</code>), <code>1 = OFF = u</code> (<code>uu</code>). 4-channel <code>Flipper2</code>: <code>(1,1)→uu</code>, <code>(1,0)→ud</code>, <code>(0,0)→dd</code>, <code>(0,1)→du</code>.</p>
        <p><b>Full Repository Docs:</b> <a href="{DOCS_BASE_URL}/user_guide.md">docs/user_guide.md</a> &bull; <a href="{DOCS_BASE_URL}/reduction.md">docs/reduction.md</a> &bull; <a href="{DOCS_BASE_URL}/off_specular.md">docs/off_specular.md</a> &bull; <a href="{DOCS_BASE_URL}/normalization.md">docs/normalization.md</a></p>
      </div>
    </body>
    </html>
    """


class QuickGuideDialog(QDialog):
    """Compact 1-page Quick Guide dialog (Help ▸ Quick Guide…, F1)."""

    def __init__(self, parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
        super().__init__(parent)
        self._is_dark = (
            bool(is_dark)
            if is_dark is not None
            else bool(getattr(parent, "is_dark_mode", False))
        )
        self.setWindowTitle("pySAview — Quick Guide")
        self.resize(700, 620)
        self.setMinimumSize(460, 380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setAccessibleName("pySAview Quick Guide content")
        self.browser.setHtml(_quick_guide_html(self._is_dark))
        layout.addWidget(self.browser, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_close = QPushButton("Close")
        self.btn_close.setDefault(True)
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        self.browser.setHtml(_quick_guide_html(self._is_dark))


SHORTCUT_ENTRIES: tuple[tuple[str, str], ...] = (
    # Global — File & Session
    ("Ctrl+O", "Open / Add scan or reduced file(s)"),
    ("Ctrl+Shift+O", "Open self-contained session (.pysaview.h5)"),
    ("Ctrl+S", "Save session (.pysaview.h5)"),
    ("Ctrl+Shift+S", "Save session as…"),
    ("Ctrl+Shift+I", "Set import folder"),
    ("Shift+F5", "Refresh import folder"),
    ("Ctrl+E", "Open example NeXus scans (5572 & 5594)"),
    ("Ctrl+W / Delete", "Unload active scan (Delete in Loaded Scans list)"),
    ("F5", "Reload active scan from disk"),
    ("Ctrl+Shift+E", "Export reflectivity data (tab-delimited TSV)"),
    ("Ctrl+Shift+B", "Batch export checked scans (Export All…)"),
    ("Ctrl+,", "Open Preferences"),
    ("Ctrl+Q", "Exit pySAview"),
    # Global — View & Help
    ("Ctrl+B", "Minimize or expand Loaded Scans sidebar"),
    ("Ctrl+D", "Toggle Dark Mode"),
    ("Ctrl+1 … Ctrl+5", "Switch tab (Hierarchy, Charts, Detector, 2D Map, Metadata)"),
    ("Ctrl+Tab / Ctrl+Shift+Tab", "Next / previous top-level tab"),
    ("F1", "Open Quick Guide"),
    ("F2", "Open Keyboard & Plot Shortcuts"),
    # Per-tab shortcuts
    ("L", "Scan Charts / Detector Image / 2D Map: Toggle Log Y or Log intensity scale"),
    ("Shift+L", "Scan Charts: Toggle Log X axis"),
    ("Q", "Scan Charts: Toggle X axis between θ and Q"),
    ("F", "Scan Charts / Detector Image / 2D Map: Fit / auto-range plot view"),
    ("Space / ← → / Home", "Scan Charts (Shade slider): Switch handle, nudge 5% (Shift 1%), reset"),
    ("← / →", "Detector Image: Previous / next detector frame"),
    ("↑ ↓ ← → (Shift 10×)", "2D Map: Nudge active 1D cut crosshair"),
    ("Ctrl+F", "File Hierarchy & Metadata: Focus search / filter input"),
    # PyQtGraph built-in plot controls (all plots)
    ("Left-drag (plot area)", "PyQtGraph: Pan plot (or draw zoom rectangle in Box Zoom mode)"),
    ("Right-drag (plot area)", "PyQtGraph: Zoom X and Y axes independently (horizontal = X, vertical = Y)"),
    ("Mouse wheel (plot area)", "PyQtGraph: Zoom in / out around cursor"),
    ("Wheel / drag on axis", "PyQtGraph: Zoom or pan only that single axis (X or Y)"),
    ("Right-click (plot area)", "PyQtGraph: Context menu (Export Image…, View All, mouse & axis options)"),
    ("Click \"A\" (bottom-left)", "PyQtGraph: Auto-range / fit all data in plot"),
    ("+ / − / Backspace (Box Zoom)", "PyQtGraph: Step forward / back / reset box-zoom history"),
)


class ShortcutsDialog(QDialog):
    """Clean read-only 2-column keyboard shortcuts reference (Help ▸ Keyboard Shortcuts…)."""

    def __init__(self, parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
        super().__init__(parent)
        self._is_dark = (
            bool(is_dark)
            if is_dark is not None
            else bool(getattr(parent, "is_dark_mode", False))
        )
        self.setWindowTitle("pySAview — Keyboard & Plot Shortcuts")
        self.resize(700, 620)
        self.setMinimumSize(460, 360)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.lbl_intro = QLabel(
            "Global, per-tab, and PyQtGraph plot shortcuts (single-key shortcuts pause while editing text or spinboxes)."
        )
        self.lbl_intro.setWordWrap(True)
        set_semantic_role(self.lbl_intro, "muted", is_dark=self._is_dark)
        self.lbl_intro.setStyleSheet(
            f"color: {semantic_colors(self._is_dark)['muted']}; background-color: transparent;"
        )
        layout.addWidget(self.lbl_intro)

        self.table = QTableWidget(len(SHORTCUT_ENTRIES), 2)
        self.table.setHorizontalHeaderLabels(["Shortcut", "Action"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setAccessibleName("Keyboard shortcuts table")

        for row, (shortcut, action) in enumerate(SHORTCUT_ENTRIES):
            key_item = QTableWidgetItem(shortcut)
            font = key_item.font()
            font.setBold(True)
            key_item.setFont(font)
            act_item = QTableWidgetItem(action)
            self.table.setItem(row, 0, key_item)
            self.table.setItem(row, 1, act_item)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.resizeRowsToContents()
        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_close = QPushButton("Close")
        self.btn_close.setDefault(True)
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def set_theme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        set_semantic_role(self.lbl_intro, "muted", is_dark=self._is_dark)
        self.lbl_intro.setStyleSheet(
            f"color: {semantic_colors(self._is_dark)['muted']}; background-color: transparent;"
        )


def build_about_html(is_dark: bool = False) -> str:
    """Return the concise, dynamically versioned HTML for Help ▸ About pySAview."""
    ver = get_app_version()
    # High-contrast accessible link color for both themes (WCAG AA >= 4.5:1):
    # #7dd3fc on Dark (#0b1120 -> 11.9:1), #0369a1 on Light (#f1f5f9 -> 5.4:1).
    link_color = "#7dd3fc" if is_dark else "#0369a1"
    link_style = f'style="color: {link_color}; text-decoration: underline;"'
    return (
        f"<h3>pySAview {ver}</h3>"
        "<p>Desktop viewer, pySAred 1.5.3 data reduction suite, and 2D off-specular map explorer "
        "for ILL SuperADAM polarized neutron reflectometry.</p>"
        "<ul>"
        "<li><b>Formats:</b> Raw NeXus (<code>.nxs</code> / <code>.h5</code>) and pre-reduced pySAred / pySAred_EH "
        "(<code>.dat</code> + summary <code>.txt</code>)</li>"
        "<li><b>Polarization:</b> 2-channel (<code>u</code>/<code>d</code>) and 4-channel <code>Flipper2</code> "
        "(<code>uu</code>/<code>ud</code>/<code>dd</code>/<code>du</code>) across Scan Charts, Detector Image, and 2D Map</li>"
        "<li><b>Reduction &amp; Maps:</b> Per-scan Signal &amp; Background ROIs, overillumination, sample curvature, "
        "auto-plateau scaling, pySAred <code>.dat</code> export, and calibrated <code>α_i vs α_f</code> / <code>Qx vs Qz</code> maps</li>"
        "<li><b>Sessions &amp; Safety:</b> Portable self-contained <code>.pysaview.h5</code> sessions; original "
        "measurement files are strictly read-only and never overwritten</li>"
        "</ul>"
        f'<p><b>Documentation:</b> '
        f'<a href="{REPO_URL}" {link_style}>GitHub Repository</a> &bull; '
        f'<a href="{DOCS_BASE_URL}/user_guide.md" {link_style}>User Guide</a> &bull; '
        f'<a href="{DOCS_BASE_URL}/reduction.md" {link_style}>Reduction</a> &bull; '
        f'<a href="{DOCS_BASE_URL}/off_specular.md" {link_style}>Off-Specular Maps</a></p>'
    )


def show_about_dialog(parent: QWidget | None = None) -> None:
    """Display the About pySAview dialog."""
    is_dark = bool(getattr(parent, "is_dark_mode", False))
    QMessageBox.about(parent, "About pySAview", build_about_html(is_dark=is_dark))
