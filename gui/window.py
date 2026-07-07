import re
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from core.engine import SimulationEngine
from gui.analysis_panel import AnalysisPanel
from gui.animator import Animator
from gui.canvas_panel import CanvasPanel
from gui.flow_viz import FlowVisualizer, MAX_N, N_DEFAULT
from core.equilibria import find_equilibria
from plotter import NC_RES

pg.setConfigOptions(antialias=True)

# ── math namespace available in expressions ───────────────────────────────────

_NS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "abs": np.abs, "pi": np.pi, "e": np.e, "np": np,
}

_IMPLICIT_MUL = re.compile(r"(\d)(e(?![+\-]?\d)|[a-df-zA-DF-Z(])")


def _preprocess(expr: str) -> str:
    return _IMPLICIT_MUL.sub(r"\1*\2", expr)


# ── styles ────────────────────────────────────────────────────────────────────

_INPUT = """
QLineEdit {
    background: #222;
    color: #d0d0d0;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 3px 8px;
    font-family: monospace;
    font-size: 13px;
}
QLineEdit:focus { border-color: #4a7cc4; }
QLineEdit[error="true"] { border-color: #c44a4a; }
"""

_SPIN = """
QDoubleSpinBox {
    background: #222;
    color: #c0c0c0;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 2px 2px;
    font-size: 12px;
    min-width: 58px;
    max-width: 72px;
}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    background: #2e2e2e;
    width: 14px;
    border: none;
}
"""

_BTN_APPLY = """
QPushButton {
    background: #2a4a7a;
    color: #c8d8f0;
    border: none;
    border-radius: 3px;
    padding: 5px 16px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover   { background: #3a5a8a; }
QPushButton:pressed { background: #1a3a6a; }
"""

_BTN_CLEAR = """
QPushButton {
    background: transparent;
    color: #666;
    border: 1px solid #2e2e2e;
    border-radius: 3px;
    padding: 5px 16px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover   { background: #252525; color: #999; }
QPushButton:pressed { background: #1c1c1c; }
"""

_BTN_ANALYSIS = """
QPushButton {
    background: transparent;
    color: #666;
    border: 1px solid #2e2e2e;
    border-radius: 3px;
    padding: 5px 14px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover   { background: #252525; color: #999; }
QPushButton:checked {
    background: #1a2a1a;
    color: #80c080;
    border-color: #3a6a3a;
}
QPushButton:checked:hover { background: #203020; }
"""

_BTN_FLOW = """
QPushButton {
    background: #18201a;
    color: #4a9a5a;
    border: 1px solid #2a5a35;
    border-radius: 3px;
    padding: 5px 14px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton:hover { background: #1e2a20; }
QPushButton:!checked {
    background: transparent;
    color: #404040;
    border-color: #282828;
}
QPushButton:!checked:hover { background: #202020; color: #666; }
"""

_LBL = "color: #606060; font-size: 12px;"

_FLOW_SLIDER = """
QSlider::groove:horizontal {
    height: 3px; background: #1e2a1e; border-radius: 1px;
}
QSlider::sub-page:horizontal {
    background: #2a5a35; border-radius: 1px;
}
QSlider::handle:horizontal {
    background: #4a9a5a; width: 8px; height: 8px;
    margin: -3px 0; border-radius: 4px;
}
"""


# ── window ────────────────────────────────────────────────────────────────────

class SimulatorWindow(QMainWindow):
    W, H = 1100, 700

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Vector Field Plotter")
        self.resize(self.W, self.H)
        self.setStyleSheet("background-color: #181818;")

        self._engine          = SimulationEngine()
        self._ode_f: Optional[Callable] = None
        self._params: dict[str, float] = {}
        self._show_nullclines  = False
        self._show_equilibria  = False

        central = QWidget()
        central.setStyleSheet("background-color: #181818;")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Content row: canvas + collapsible analysis panel
        content = QWidget()
        content_row = QHBoxLayout(content)
        content_row.setContentsMargins(0, 0, 0, 0)
        content_row.setSpacing(0)

        self._canvas = CanvasPanel(parent=content)
        self._canvas.set_on_click(self._on_canvas_click)
        self._canvas.set_on_view_changed(self._on_view_changed)
        self._canvas.set_on_axis_rename(self._on_axis_rename)
        content_row.addWidget(self._canvas, 1)

        self._analysis_panel = AnalysisPanel(parent=content)
        self._analysis_panel.set_on_nullclines_toggled(self._toggle_nullclines)
        self._analysis_panel.set_on_eq_toggled(self._toggle_equilibria)
        self._analysis_panel.set_on_params_changed(self._on_params_changed)
        self._analysis_panel.setVisible(False)
        content_row.addWidget(self._analysis_panel)

        root.addWidget(content, 1)

        self._animator  = Animator(self._canvas.plotter, self._engine)
        self._flow_viz  = FlowVisualizer(self._canvas.plotter._pw, self._engine)

        root.addWidget(self._build_equation_bar())

        self._apply()

    # ── equation bar ──────────────────────────────────────────────────────

    def _build_equation_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(56)
        bar.setStyleSheet("background: #141414; border-top: 1px solid #252525;")

        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 0, 20, 0)
        row.setSpacing(10)

        # Expression inputs
        row.addWidget(self._lbl("ẋ ="))
        self._dx_edit = self._line_edit("-y")
        row.addWidget(self._dx_edit, 2)

        row.addWidget(self._lbl("ẏ ="))
        self._dy_edit = self._line_edit("x")
        row.addWidget(self._dy_edit, 2)

        row.addWidget(self._separator())

        # x span (single value = total width of view)
        self._x_axis_lbl = self._lbl("x")
        row.addWidget(self._x_axis_lbl)
        self._x_span = self._spinbox(20.0, lo=0.01)
        row.addWidget(self._x_span)

        # y span
        self._y_axis_lbl = self._lbl("y")
        row.addWidget(self._y_axis_lbl)
        self._y_span = self._spinbox(20.0, lo=0.01)
        row.addWidget(self._y_span)

        row.addWidget(self._separator())

        # Buttons
        apply_btn = QPushButton("APPLY")
        apply_btn.setStyleSheet(_BTN_APPLY)
        apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        apply_btn.clicked.connect(self._apply)
        row.addWidget(apply_btn)

        clear_btn = QPushButton("CLEAR")
        clear_btn.setStyleSheet(_BTN_CLEAR)
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self._animator.clear)
        row.addWidget(clear_btn)

        flow_btn = QPushButton("FLOW")
        flow_btn.setStyleSheet(_BTN_FLOW)
        flow_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        flow_btn.setCheckable(True)
        flow_btn.setChecked(True)
        flow_btn.toggled.connect(self._flow_viz.set_enabled)
        row.addWidget(flow_btn)

        # Particle count slider
        self._n_slider = QSlider(Qt.Orientation.Horizontal)
        self._n_slider.setRange(10, MAX_N)
        self._n_slider.setSingleStep(10)
        self._n_slider.setPageStep(50)
        self._n_slider.setValue(N_DEFAULT)
        self._n_slider.setFixedWidth(88)
        self._n_slider.setStyleSheet(_FLOW_SLIDER)
        self._n_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self._n_slider.valueChanged.connect(self._on_particle_count)
        self._n_label = QLabel(str(N_DEFAULT))
        self._n_label.setStyleSheet("color: #4a9a5a; font-size: 11px; font-family: monospace;")
        self._n_label.setFixedWidth(28)
        row.addWidget(self._n_slider)
        row.addWidget(self._n_label)

        analysis_btn = QPushButton("ANALYSIS ▶")
        analysis_btn.setStyleSheet(_BTN_ANALYSIS)
        analysis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        analysis_btn.setCheckable(True)
        analysis_btn.toggled.connect(self._toggle_analysis_panel)
        row.addWidget(analysis_btn)
        self._analysis_btn = analysis_btn

        self._dx_edit.returnPressed.connect(self._apply)
        self._dy_edit.returnPressed.connect(self._apply)

        return bar

    # ── actions ───────────────────────────────────────────────────────────

    def _apply(self) -> None:
        x_span = self._x_span.value()
        y_span = self._y_span.value()
        x_bounds = (-x_span / 2, x_span / 2)
        y_bounds = (-y_span / 2, y_span / 2)

        f = self._build_ode(self._dx_edit.text(), self._dy_edit.text())
        self._mark_error(f is None)
        if f is None:
            return

        self._ode_f = f
        self._animator.clear()
        vb = self._canvas.plotter._pw.getPlotItem().getViewBox()
        vb.setRange(xRange=x_bounds, yRange=y_bounds, padding=0)
        grid = self._engine.compute_field(f, x_bounds, y_bounds)
        self._canvas.plotter.plot_field(grid)
        self._flow_viz.set_ode(f, x_bounds, y_bounds)
        if self._show_nullclines:
            self._recompute_nullclines(x_bounds, y_bounds)
        if self._show_equilibria:
            self._recompute_equilibria(x_bounds, y_bounds)

    def _on_view_changed(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> None:
        for sb, span in (
            (self._x_span, x_bounds[1] - x_bounds[0]),
            (self._y_span, y_bounds[1] - y_bounds[0]),
        ):
            sb.blockSignals(True)
            sb.setValue(span)
            sb.blockSignals(False)

        self._flow_viz.update_bounds(x_bounds, y_bounds)
        if self._ode_f is None:
            return
        grid = self._engine.compute_field(self._ode_f, x_bounds, y_bounds)
        self._canvas.plotter.plot_field(grid)
        if self._show_nullclines:
            self._recompute_nullclines(x_bounds, y_bounds)
        if self._show_equilibria:
            self._recompute_equilibria(x_bounds, y_bounds)

    def _on_particle_count(self, n: int) -> None:
        self._n_label.setText(str(n))
        self._flow_viz.set_particle_count(n)

    def _on_canvas_click(self, x: float, y: float) -> None:
        if self._ode_f is not None:
            self._animator.add(self._ode_f, np.array([x, y], dtype=float))

    def _toggle_analysis_panel(self, checked: bool) -> None:
        self._analysis_panel.setVisible(checked)
        self._analysis_btn.setText("ANALYSIS ◀" if checked else "ANALYSIS ▶")

    def _toggle_nullclines(self, checked: bool) -> None:
        self._show_nullclines = checked
        if checked:
            xb, yb = self._canvas.current_bounds()
            self._recompute_nullclines(xb, yb)
        else:
            self._canvas.plotter.clear_nullclines()

    def _toggle_equilibria(self, checked: bool) -> None:
        self._show_equilibria = checked
        if checked:
            xb, yb = self._canvas.current_bounds()
            self._recompute_equilibria(xb, yb)
        else:
            self._canvas.plotter.clear_equilibria()

    def _recompute_nullclines(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> None:
        if self._ode_f is None:
            return
        n = NC_RES
        grid = self._engine.compute_field(self._ode_f, x_bounds, y_bounds, grid_size=n)
        dx_2d = grid.vectors[:, 0].reshape(n, n)
        dy_2d = grid.vectors[:, 1].reshape(n, n)
        self._canvas.plotter.plot_nullclines(dx_2d, dy_2d, x_bounds, y_bounds)

    def _recompute_equilibria(
        self,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> None:
        if self._ode_f is None:
            return
        eqs = find_equilibria(self._ode_f, x_bounds, y_bounds)
        self._canvas.plotter.plot_equilibria(eqs)

    def _on_params_changed(self, params: dict[str, float]) -> None:
        self._params.clear()
        self._params.update(params)
        if self._ode_f is None:
            return
        xb, yb = self._canvas.current_bounds()
        grid = self._engine.compute_field(self._ode_f, xb, yb)
        self._canvas.plotter.plot_field(grid)
        if self._show_nullclines:
            self._recompute_nullclines(xb, yb)
        if self._show_equilibria:
            self._recompute_equilibria(xb, yb)

    def _on_axis_rename(self, orientation: str, label: str) -> None:
        if orientation == "bottom":
            self._x_axis_lbl.setText(label)
        elif orientation == "left":
            self._y_axis_lbl.setText(label)

    # ── helpers ───────────────────────────────────────────────────────────

    def _build_ode(self, dx_expr: str, dy_expr: str) -> Optional[Callable]:
        """Compile expression strings into an ODE callable using self._params."""
        dx = _preprocess(dx_expr.strip())
        dy = _preprocess(dy_expr.strip())
        if not dx or not dy:
            return None
        params = self._params  # mutable reference — closure sees live updates
        try:
            def f(t, z):
                env = {**_NS, **params, "x": z[0], "y": z[1]}
                with np.errstate(over="ignore", invalid="ignore"):
                    return np.array([eval(dx, env), eval(dy, env)], dtype=float)
            f(0.0, np.zeros(2))
            return f
        except Exception as err:
            print(f"[expression error] {err}")
            return None

    def _mark_error(self, error: bool) -> None:
        for w in (self._dx_edit, self._dy_edit):
            w.setProperty("error", "true" if error else "false")
            w.style().unpolish(w)
            w.style().polish(w)

    @staticmethod
    def _lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(_LBL)
        return lbl

    @staticmethod
    def _line_edit(default: str) -> QLineEdit:
        w = QLineEdit(default)
        w.setStyleSheet(_INPUT)
        return w

    @staticmethod
    def _spinbox(value: float, lo: float = -1e6) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(lo, 1e6)
        sb.setDecimals(1)
        sb.setSingleStep(1.0)
        sb.setValue(value)
        sb.setFrame(False)
        sb.setStyleSheet(_SPIN)
        return sb

    @staticmethod
    def _separator() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet("color: #2a2a2a;")
        line.setFixedWidth(1)
        return line
