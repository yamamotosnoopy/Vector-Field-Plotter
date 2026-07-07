from typing import Callable, Optional

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from core.engine import FieldGrid
from plotter import ClickableAxisItem, VectorFieldPlotter

_WHEEL_DEBOUNCE_MS = 80


class CanvasPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #181818;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._on_axis_rename: Optional[Callable[[str, str], None]] = None

        x_axis = ClickableAxisItem("bottom", on_rename=self._handle_axis_rename)
        y_axis = ClickableAxisItem("left",   on_rename=self._handle_axis_rename)

        self._pw = pg.PlotWidget(axisItems={"bottom": x_axis, "left": y_axis})
        layout.addWidget(self._pw)

        self._plotter = VectorFieldPlotter(self._pw)
        self._plotter.setup_canvas()
        self._plotter.toggle_grid(True)

        self._on_click: Optional[Callable[[float, float], None]] = None
        self._on_view_changed: Optional[Callable[[tuple, tuple], None]] = None
        self._panning = False

        self._pw.scene().sigMouseClicked.connect(self._handle_click)

        # Fallback debounce for physical scroll wheels (no phase info).
        self._wheel_debounce = QTimer(self)
        self._wheel_debounce.setSingleShot(True)
        self._wheel_debounce.setInterval(_WHEEL_DEBOUNCE_MS)
        self._wheel_debounce.timeout.connect(self._fire_view_changed)

        self._pw.viewport().installEventFilter(self)

        # Prevent the bottom axis label from disappearing at extreme zoom levels.
        self._pw.getAxis("bottom").setHeight(48)

    @property
    def plotter(self) -> VectorFieldPlotter:
        return self._plotter

    def set_on_click(self, cb: Callable[[float, float], None]) -> None:
        self._on_click = cb

    def set_on_view_changed(self, cb: Callable[[tuple, tuple], None]) -> None:
        self._on_view_changed = cb

    def set_on_axis_rename(self, cb: Callable[[str, str], None]) -> None:
        self._on_axis_rename = cb

    def current_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        vb = self._pw.getPlotItem().getViewBox()
        [[x0, x1], [y0, y1]] = vb.viewRange()
        return (x0, x1), (y0, y1)

    def load_field(self, grid: FieldGrid) -> None:
        self._plotter.plot_field(grid)

    def eventFilter(self, obj, event) -> bool:
        t = event.type()
        if t == QEvent.Type.MouseButtonPress:
            self._panning = True
        elif t == QEvent.Type.MouseButtonRelease:
            self._panning = False
            self._wheel_debounce.stop()
            self._fire_view_changed()
        elif t == QEvent.Type.Wheel:
            if not self._panning:
                phase = event.phase()
                if phase == Qt.ScrollPhase.ScrollEnd:
                    # Trackpad: fingers lifted — fire immediately.
                    self._wheel_debounce.stop()
                    self._fire_view_changed()
                elif phase == Qt.ScrollPhase.NoScrollPhase:
                    # Physical mouse wheel: no phase info, use debounce.
                    self._wheel_debounce.start()
                # ScrollBegin / ScrollUpdate: gesture in progress, do nothing.
        return False

    def _fire_view_changed(self) -> None:
        if self._on_view_changed:
            xb, yb = self.current_bounds()
            self._on_view_changed(xb, yb)

    def _handle_axis_rename(self, orientation: str, label: str) -> None:
        if self._on_axis_rename:
            self._on_axis_rename(orientation, label)

    def _handle_click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.double():
            return
        vb = self._pw.getPlotItem().getViewBox()
        pos = event.scenePos()
        if not vb.sceneBoundingRect().contains(pos):
            return
        p = vb.mapSceneToView(pos)
        if self._on_click:
            self._on_click(p.x(), p.y())
