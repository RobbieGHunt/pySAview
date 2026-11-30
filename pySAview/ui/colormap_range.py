"""Full colormap preview with shared-range draggable & keyboard-accessible arrow handles."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from pySAview.core.colormaps import colormaps
from pySAview.core.curve_colors import DEFAULT_SHADE_RANGE


class ColormapRange(QWidget):
    rangeChanged = pyqtSignal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.low, self.high = DEFAULT_SHADE_RANGE
        self.colormap = "Blues"
        self._drag: str | None = None
        self._active_handle: str = "low"
        self._is_dark: bool = False
        self._theme_explicit: bool = False
        self.setFixedHeight(36)
        self.setMinimumWidth(80)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Colormap shade range")
        self.setAccessibleDescription(
            "Adjust the low and high colormap shade range. Press Left or Right to nudge by 5%, "
            "Shift+Left or Shift+Right for 1%, Space to switch active handle, Home or End to reset."
        )
        self._tooltip()

    def _tooltip(self) -> None:
        active = "low" if self._active_handle == "low" else "high"
        self.setToolTip(
            f"Drag arrows or use Left/Right keys (Space switches low/high; active: {active}) "
            f"to choose shades: {self.low:.0%}–{self.high:.0%}. Shared across spin channels."
        )

    def setRange(self, low: float, high: float) -> None:
        self.low = max(0.0, min(float(low), 1.0))
        self.high = max(self.low, min(float(high), 1.0))
        self._tooltip()
        self.update()

    def setColormap(self, name: str) -> None:
        self.colormap = name
        self.update()

    def setTheme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        self._theme_explicit = True
        self.update()

    def _is_dark_effective(self) -> bool:
        if self._theme_explicit:
            return self._is_dark
        return self.palette().window().color().lightness() < 128

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        dark = self._is_dark_effective()
        left, span = 8, max(1, self.width() - 17)
        cmap = colormaps[self.colormap]
        for i in range(span + 1):
            rgba = cmap(i / span)
            painter.setPen(QColor.fromRgbF(*rgba))
            painter.drawLine(left + i, 3, left + i, 17)

        # Subtle border around the colormap bar
        border_col = QColor("#475569" if dark else "#cbd5e1")
        painter.setPen(QPen(border_col, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(left, 3, span, 14)

        # Visible keyboard focus ring
        has_focus = self.hasFocus()
        if has_focus:
            focus_col = QColor("#38bdf8" if dark else "#0284c7")
            painter.setPen(QPen(focus_col, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 4, 4)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        inactive_fill = QColor("#cbd5e1" if dark else "#1e293b")
        inactive_stroke = QColor("#0f172a" if dark else "#ffffff")
        active_fill = QColor("#38bdf8" if dark else "#0284c7")
        active_stroke = QColor("#0f172a" if dark else "#ffffff")

        handles = (("low", self.low), ("high", self.high))
        # Draw inactive handle first so the active handle is always cleanly on top when overlapping
        ordered = sorted(handles, key=lambda h: h[0] == self._active_handle)
        for name, position in ordered:
            x = left + span * position
            is_active = has_focus and (name == self._active_handle)
            painter.setPen(QPen(active_stroke if is_active else inactive_stroke, 1.5 if is_active else 1.0))
            painter.setBrush(active_fill if is_active else inactive_fill)
            painter.drawPolygon(QPolygonF([QPointF(x, 16), QPointF(x - 6, 30), QPointF(x + 6, 30)]))

    def focusInEvent(self, event) -> None:
        if event.reason() == Qt.FocusReason.BacktabFocusReason:
            self._active_handle = "high"
        elif event.reason() == Qt.FocusReason.TabFocusReason:
            self._active_handle = "low"
        self._tooltip()
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        self.update()
        super().focusOutEvent(event)

    def focusNextPrevChild(self, next_child: bool) -> bool:
        if next_child and self._active_handle == "low":
            self._active_handle = "high"
            self._tooltip()
            self.update()
            return False
        if (not next_child) and self._active_handle == "high":
            self._active_handle = "low"
            self._tooltip()
            self.update()
            return False
        return super().focusNextPrevChild(next_child)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Space:
            self._active_handle = "high" if self._active_handle == "low" else "low"
            self._tooltip()
            self.update()
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = 0.01 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 0.05
            delta = -step if key == Qt.Key.Key_Left else step
            if self._active_handle == "low":
                new_low = max(0.0, min(self.high, round(self.low + delta, 4)))
                self.setRange(new_low, self.high)
            else:
                new_high = max(self.low, min(1.0, round(self.high + delta, 4)))
                self.setRange(self.low, new_high)
            self.rangeChanged.emit(self.low, self.high)
            event.accept()
            return
        if key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            self.setRange(*DEFAULT_SHADE_RANGE)
            self.rangeChanged.emit(self.low, self.high)
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            position = self._position(event)
            if self.low == self.high:
                # Avoid locking both handles together when they meet (e.g. at 0.0).
                self._drag = "high" if position >= self.high else "low"
            else:
                self._drag = "low" if abs(position - self.low) <= abs(position - self.high) else "high"
            self._active_handle = self._drag
            self._move(event)

    def _position(self, event) -> float:
        return max(0.0, min(1.0, (event.position().x() - 8) / max(1, self.width() - 17)))

    def _move(self, event) -> None:
        position = self._position(event)
        if self._drag == "low":
            self.setRange(min(position, self.high), self.high)
        elif self._drag == "high":
            self.setRange(self.low, max(position, self.low))
        self.rangeChanged.emit(self.low, self.high)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._move(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            self._move(event)
            self._drag = None
