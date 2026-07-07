from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QInputDialog
from pyqtgraph.Qt import QtGui

from core.engine import FieldGrid
from core.equilibria import STABILITY_COLORS, STABILITY_LABELS

BG_COLOR     = "#181818"
AXIS_PEN     = pg.mkPen("#606060", width=1)
AXIS_TEXT    = pg.mkPen("#909090")
ZERO_PEN     = pg.mkPen("#a0a0a8", width=1.5)
DX_NULL_PEN  = pg.mkPen("#e07878", width=1.5)   # dx/dt = 0  (red)
DY_NULL_PEN  = pg.mkPen("#78b4e0", width=1.5)   # dy/dt = 0  (blue)
GRID_ALPHA   = 0.18
ARROW_SIZE   = 11
ARROW_ALPHA  = 165
NC_RES       = 100   # nullcline grid resolution

# Equilibrium marker styles per stability type
_EQ_STYLE: dict[str, dict] = {
    "stable_node":     dict(symbol="o", brush="#5ad98a", pen=None,      size=13),
    "unstable_node":   dict(symbol="o", brush="#e06868", pen=None,      size=13),
    "stable_spiral":   dict(symbol="o", brush="#5ad98a", pen="#d0ffe8", size=14),
    "unstable_spiral": dict(symbol="o", brush="#e06868", pen="#ffd0d0", size=14),
    "saddle":          dict(symbol="x", brush=None,      pen="#d4a84b", size=15),
    "center":          dict(symbol="d", brush="#a080d8", pen=None,      size=13),
    "degenerate":      dict(symbol="s", brush="#606060", pen=None,      size=11),
}

_ARROW_LOW  = np.array([60,  95, 130], dtype=float)
_ARROW_HIGH = np.array([195, 225, 245], dtype=float)

TRAJ_COLORS = [
    "#5b8dd9", "#d97b5b", "#5bd9a0", "#c45bd9",
    "#d9c45b", "#d95b7b", "#5bd9d9", "#9dd95b",
]


class ClickableAxisItem(pg.AxisItem):
    """Axis whose label text opens a rename dialog when clicked."""

    def __init__(self, orientation: str, on_rename: Optional[Callable[[str, str], None]] = None, **kw):
        super().__init__(orientation, **kw)
        self._on_rename = on_rename
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def mouseClickEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        label_rect = self.label.mapRectToParent(self.label.boundingRect())
        if not label_rect.contains(event.pos()):
            return
        current = getattr(self, "labelText", None) or self.label.toPlainText()
        text, ok = QInputDialog.getText(
            None, "Rename axis", f"New label for {self.orientation} axis:", text=current
        )
        if ok and text.strip():
            self.setLabel(text.strip())
            if self._on_rename:
                self._on_rename(self.orientation, text.strip())
        event.accept()


class VectorFieldPlotter:
    def __init__(self, plot_widget) -> None:
        self._pw = plot_widget
        self._field_item: Optional[pg.ScatterPlotItem] = None
        self._arrow_path = self._make_arrow_path()
        self._trajs: dict[int, pg.PlotCurveItem] = {}
        self._next_id: int = 0
        self._color_idx: int = 0
        self._zero_lines: list = []
        self._null_items: list = []
        self._eq_items:   list = []

    # ── canvas setup ─────────────────────────────────────────────────────

    def setup_canvas(
        self,
        x_label: str = "x",
        y_label: str = "y",
    ) -> None:
        self._pw.setBackground(BG_COLOR)
        self._pw.setLabel("bottom", x_label, pen=AXIS_TEXT)
        self._pw.setLabel("left",   y_label, pen=AXIS_TEXT)
        for axis in ("left", "bottom"):
            ax = self._pw.getAxis(axis)
            ax.setPen(AXIS_PEN)
            ax.setTextPen(AXIS_TEXT)

        if not self._zero_lines:
            for angle in (90, 0):
                line = pg.InfiniteLine(pos=0, angle=angle, pen=ZERO_PEN, movable=False)
                self._pw.addItem(line)
                self._zero_lines.append(line)

    def toggle_grid(self, visible: bool) -> None:
        self._pw.showGrid(x=visible, y=visible, alpha=GRID_ALPHA)

    # ── nullclines ────────────────────────────────────────────────────────

    def plot_nullclines(
        self,
        dx_2d: np.ndarray,
        dy_2d: np.ndarray,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> None:
        self.clear_nullclines()
        n = dx_2d.shape[0]
        xs = np.linspace(x_bounds[0], x_bounds[1], n)
        ys = np.linspace(y_bounds[0], y_bounds[1], n)
        for data, pen in ((dx_2d, DX_NULL_PEN), (dy_2d, DY_NULL_PEN)):
            xc, yc = self._zero_contour(data, xs, ys)
            if len(xc):
                curve = pg.PlotCurveItem(pen=pen)
                curve.setData(x=xc, y=yc, connect="finite")
                self._pw.addItem(curve)
                self._null_items.append(curve)

    @staticmethod
    def _zero_contour(
        values: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Marching-squares zero contour. Returns NaN-separated x/y arrays."""
        nan = float("nan")
        x_pts: list[float] = []
        y_pts: list[float] = []
        ny, nx = values.shape
        for j in range(ny - 1):
            for i in range(nx - 1):
                v00, v10 = values[j, i],     values[j,   i + 1]
                v01, v11 = values[j + 1, i], values[j + 1, i + 1]
                pts: list[tuple[float, float]] = []
                for va, vb, xa, ya, xb, yb in (
                    (v00, v10, xs[i],     ys[j],     xs[i + 1], ys[j]),
                    (v10, v11, xs[i + 1], ys[j],     xs[i + 1], ys[j + 1]),
                    (v01, v11, xs[i],     ys[j + 1], xs[i + 1], ys[j + 1]),
                    (v00, v01, xs[i],     ys[j],     xs[i],     ys[j + 1]),
                ):
                    if (va >= 0) != (vb >= 0):
                        t = va / (va - vb)
                        pts.append((xa + t * (xb - xa), ya + t * (yb - ya)))
                if len(pts) == 2:
                    x_pts += [pts[0][0], pts[1][0], nan]
                    y_pts += [pts[0][1], pts[1][1], nan]
        return np.array(x_pts), np.array(y_pts)

    def clear_nullclines(self) -> None:
        for item in self._null_items:
            self._pw.removeItem(item)
        self._null_items.clear()

    # ── equilibria ────────────────────────────────────────────────────────

    def plot_equilibria(self, equilibria: list) -> None:
        self.clear_equilibria()
        by_stab: dict[str, list] = {}
        for eq in equilibria:
            by_stab.setdefault(eq.stability, []).append(eq)

        for stab, eqs in by_stab.items():
            style = _EQ_STYLE.get(stab, _EQ_STYLE["degenerate"])
            xs = [e.z[0] for e in eqs]
            ys = [e.z[1] for e in eqs]
            pen   = pg.mkPen(style["pen"], width=1.5) if style["pen"] else pg.mkPen(None)
            brush = pg.mkBrush(style["brush"]) if style["brush"] else pg.mkBrush(None)
            si = pg.ScatterPlotItem(
                x=xs, y=ys,
                symbol=style["symbol"], size=style["size"],
                pen=pen, brush=brush, pxMode=True,
            )
            si.setZValue(10)
            self._pw.addItem(si)
            self._eq_items.append(si)

        for eq in equilibria:
            color = STABILITY_COLORS.get(eq.stability, "#808080")
            label = STABILITY_LABELS.get(eq.stability, eq.stability)
            ti = pg.TextItem(label, color=color, anchor=(0.5, 1.6))
            font = QtGui.QFont()
            font.setPointSize(8)
            ti.setFont(font)
            ti.setPos(eq.z[0], eq.z[1])
            ti.setZValue(11)
            self._pw.addItem(ti)
            self._eq_items.append(ti)

    def clear_equilibria(self) -> None:
        for item in self._eq_items:
            self._pw.removeItem(item)
        self._eq_items.clear()

    # ── field ─────────────────────────────────────────────────────────────

    def plot_field(self, grid: FieldGrid) -> None:
        angles = np.degrees(np.arctan2(grid.vectors[:, 1], grid.vectors[:, 0]))
        colors = self._magnitude_colors(grid.magnitudes)
        brushes = [pg.mkBrush((*c, ARROW_ALPHA)) for c in (colors * 255).astype(int)]
        symbols = [QtGui.QTransform().rotate(-float(a)).map(self._arrow_path) for a in angles]

        if self._field_item is not None:
            self._pw.removeItem(self._field_item)
        self._field_item = pg.ScatterPlotItem(
            x=grid.coords[:, 0], y=grid.coords[:, 1],
            symbol=symbols, brush=brushes, pen=pg.mkPen(None), size=ARROW_SIZE,
        )
        self._pw.addItem(self._field_item)

    # ── trajectories ──────────────────────────────────────────────────────

    def add_trajectory(self) -> int:
        color = TRAJ_COLORS[self._color_idx % len(TRAJ_COLORS)]
        self._color_idx += 1
        curve = pg.PlotCurveItem(pen=pg.mkPen(color, width=1.5), antialias=True)
        self._pw.addItem(curve)
        idx = self._next_id
        self._trajs[idx] = curve
        self._next_id += 1
        return idx

    def update_trajectory(self, idx: int, states: np.ndarray) -> None:
        if idx in self._trajs:
            self._trajs[idx].setData(x=states[:, 0], y=states[:, 1])

    def clear_trajectories(self) -> None:
        for curve in self._trajs.values():
            self._pw.removeItem(curve)
        self._trajs.clear()
        self._next_id = 0
        self._color_idx = 0

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _make_arrow_path() -> QtGui.QPainterPath:
        p = QtGui.QPainterPath()
        p.moveTo(0.5, 0.0)
        p.lineTo(0.1, 0.3)
        p.lineTo(0.1, 0.1)
        p.lineTo(-0.5, 0.1)
        p.lineTo(-0.5, -0.1)
        p.lineTo(0.1, -0.1)
        p.lineTo(0.1, -0.3)
        p.closeSubpath()
        return p

    @staticmethod
    def _magnitude_colors(values: np.ndarray) -> np.ndarray:
        vmin, vmax = values.min(), values.max()
        t = ((values - vmin) / (vmax - vmin + 1e-12)) ** 0.55
        rgb = _ARROW_LOW + t[:, None] * (_ARROW_HIGH - _ARROW_LOW)
        return rgb / 255.0
