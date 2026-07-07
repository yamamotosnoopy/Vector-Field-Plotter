"""
Particle-flow background visualisation.

Each particle is a connected PlotCurveItem (continuous line) with a bright
ScatterPlotItem head-dot.  Particles move for MAX_AGE ticks, then continue
moving for FADE_LEN more ticks while their alpha linearly drops to zero — no
freeze, no pop.  Initial ages are randomised so the field looks alive from the
first frame.

Particle count is dynamic: set_particle_count() adjusts N without recreating
graphics items (arrays and items are pre-allocated at MAX_N capacity).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer

from core.engine import SimulationEngine

# ── tunables ─────────────────────────────────────────────────────────────────

N_DEFAULT  = 160   # default particle count
MAX_N      = 400   # pre-allocated capacity (slider maximum)
L          = 26    # trail slots (slot 0 = newest)
DT         = 0.022 # RK4 step per tick
MS         = 24    # timer interval → ~42 fps
MAX_AGE    = 55    # fully-visible ticks
FADE_LEN   = 32    # ticks to fade from full → invisible (still moving)
DEATH_AGE  = MAX_AGE + FADE_LEN

PEAK_ALPHA = 190   # alpha at full visibility
LINE_W     = 1.6   # trail line width (px)
HEAD_SIZE  = 2.8   # head dot diameter (px)
MAX_STEP   = 0.35  # max data-units moved per RK4 step (prevents jagged curves at large r)


def _rand_color() -> tuple[int, int, int]:
    """Random blue-cyan hue, narrow band."""
    r = int(np.random.uniform(90, 180))
    g = int(np.random.uniform(175, 235))
    return (r, g, 255)


# ── FlowVisualizer ────────────────────────────────────────────────────────────

class FlowVisualizer:
    def __init__(self, plot_widget: pg.PlotWidget, engine: SimulationEngine) -> None:
        self._pw     = plot_widget
        self._engine = engine
        self._f: Optional[Callable] = None
        self._xb     = (-10.0, 10.0)
        self._yb     = (-10.0, 10.0)
        self._on     = True
        self._n      = N_DEFAULT

        # Pre-allocated state arrays (MAX_N capacity)
        self._pos    = np.zeros((MAX_N, 2))
        self._trails = np.zeros((MAX_N, L, 2))
        self._ages   = np.full(MAX_N, DEATH_AGE + 1, dtype=int)
        self._colors: list[tuple[int, int, int]] = [_rand_color() for _ in range(MAX_N)]
        self._cached_alpha = np.full(MAX_N, -1, dtype=int)

        # Pre-allocated graphics items (MAX_N capacity)
        self._curves: list[pg.PlotCurveItem]   = []
        self._heads:  list[pg.ScatterPlotItem] = []
        for _ in range(MAX_N):
            curve = pg.PlotCurveItem(
                pen=pg.mkPen((150, 200, 255, 0), width=LINE_W),
                antialias=True,
                skipFiniteCheck=True,
            )
            curve.setZValue(-3)
            self._pw.addItem(curve)
            self._curves.append(curve)

            head = pg.ScatterPlotItem(
                pen=None, brush=pg.mkBrush(220, 240, 255, 0),
                size=HEAD_SIZE, pxMode=True,
            )
            head.setZValue(-2)
            self._pw.addItem(head)
            self._heads.append(head)

        self._timer = QTimer()
        self._timer.setInterval(MS)
        self._timer.timeout.connect(self._tick)

    # ── public API ────────────────────────────────────────────────────────

    def set_ode(self, f: Callable, xb: tuple, yb: tuple) -> None:
        self._f  = f
        self._xb = xb
        self._yb = yb
        self._spawn_all()
        if self._on:
            self._timer.start()

    def update_bounds(self, xb: tuple, yb: tuple) -> None:
        self._xb = xb
        self._yb = yb

    def set_enabled(self, enabled: bool) -> None:
        self._on = enabled
        if enabled:
            if self._f is not None:
                self._timer.start()
        else:
            self._timer.stop()
            for i in range(self._n):
                self._curves[i].setData([], [])
                self._heads[i].setData([], [])

    def set_particle_count(self, n: int) -> None:
        """Change the active particle count. Clears excess items, respawns all."""
        n = max(10, min(MAX_N, n))
        old_n = self._n
        self._n = n
        # Clear graphics for items that are no longer active.
        for i in range(n, old_n):
            self._curves[i].setData([], [])
            self._heads[i].setData([], [])
            self._cached_alpha[i] = 0
        if self._f is not None:
            self._spawn_all()

    # ── internals ─────────────────────────────────────────────────────────

    def _spawn_all(self) -> None:
        """Spawn all active particles with staggered ages so startup looks settled."""
        n = self._n
        x0, x1 = self._xb
        y0, y1 = self._yb
        self._pos[:n, 0] = np.random.uniform(x0, x1, n)
        self._pos[:n, 1] = np.random.uniform(y0, y1, n)
        self._trails[:n] = self._pos[:n, np.newaxis, :]
        self._ages[:n]   = np.random.randint(0, MAX_AGE + 1, n)
        for i in range(n):
            self._colors[i] = _rand_color()
        self._cached_alpha[:n] = -1

    def _respawn(self, mask: np.ndarray) -> None:
        """Respawn particles indicated by mask (length self._n)."""
        cnt = int(mask.sum())
        if cnt == 0:
            return
        x0, x1 = self._xb
        y0, y1 = self._yb
        indices = np.where(mask)[0]
        pts = np.column_stack([
            np.random.uniform(x0, x1, cnt),
            np.random.uniform(y0, y1, cnt),
        ])
        self._pos[indices]    = pts
        self._trails[indices] = pts[:, np.newaxis, :]
        self._ages[indices]   = 0
        for i in indices:
            self._colors[i] = _rand_color()
        self._cached_alpha[indices] = -1

    def _oob(self, pts: np.ndarray) -> np.ndarray:
        x0, x1 = self._xb
        y0, y1 = self._yb
        mx = (x1 - x0) * 0.1
        my = (y1 - y0) * 0.1
        return (
            (pts[:, 0] < x0 - mx) | (pts[:, 0] > x1 + mx) |
            (pts[:, 1] < y0 - my) | (pts[:, 1] > y1 + my)
        )

    def _tick(self) -> None:
        if self._f is None:
            return
        n  = self._n
        f  = self._f
        p  = self._pos[:n]

        # Fix any stale inf/nan positions before using them as RK4 start.
        old_bad = ~np.isfinite(p).all(axis=1)
        if old_bad.any():
            cx = (self._xb[0] + self._xb[1]) / 2.0
            cy = (self._yb[0] + self._yb[1]) / 2.0
            self._pos[:n][old_bad] = [cx, cy]
            p = self._pos[:n]

        try:
            with np.errstate(over="ignore", invalid="ignore"):
                k1 = np.array([f(0.0, p[i]) for i in range(n)])
                # Adaptive per-particle DT: cap step at MAX_STEP data-units so
                # fast systems (e.g. speed ∝ r²) still produce smooth curves.
                speeds = np.linalg.norm(k1, axis=1)
                np.nan_to_num(speeds, nan=0.0, posinf=0.0, copy=False)
                dt = np.where(speeds > 1e-6, np.minimum(DT, MAX_STEP / speeds), DT)
                k2 = np.array([f(0.0, p[i] + .5*dt[i]*k1[i]) for i in range(n)])
                k3 = np.array([f(0.0, p[i] + .5*dt[i]*k2[i]) for i in range(n)])
                k4 = np.array([f(0.0, p[i] +    dt[i]*k3[i]) for i in range(n)])
                new = p + (dt[:, None] / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        except Exception:
            return

        bad = ~np.isfinite(new).all(axis=1)
        new[bad] = p[bad]   # keep old (already sanitised above)

        # Roll trail and advance position.
        self._trails[:n, 1:] = self._trails[:n, :-1]
        self._trails[:n, 0]  = p
        self._pos[:n]         = new
        self._ages[:n]       += 1

        # OOB or diverged → start fading immediately.
        trigger_fade = (self._oob(new) | bad) & (self._ages[:n] <= MAX_AGE)
        self._ages[:n][trigger_fade] = MAX_AGE + 1

        self._respawn(self._ages[:n] > DEATH_AGE)
        self._render()

    def _render(self) -> None:
        n = self._n
        for i in range(n):
            age   = int(self._ages[i])
            n_pts = min(age, L)

            if age <= MAX_AGE:
                alpha = PEAK_ALPHA
            elif age <= DEATH_AGE:
                alpha = int(PEAK_ALPHA * (1.0 - (age - MAX_AGE) / FADE_LEN))
            else:
                alpha = 0

            if alpha <= 0:
                if self._cached_alpha[i] != 0:
                    self._curves[i].setData([], [])
                    self._heads[i].setData([], [])
                    self._cached_alpha[i] = 0
                continue

            if n_pts < 2:
                continue

            if alpha != self._cached_alpha[i]:
                self._cached_alpha[i] = alpha
                r, g, b = self._colors[i]
                self._curves[i].setPen(pg.mkPen((r, g, b, alpha), width=LINE_W))
                head_a = min(255, int(alpha * 1.3))
                hr = min(255, r + 50)
                hg = min(255, g + 25)
                self._heads[i].setBrush(pg.mkBrush(hr, hg, b, head_a))

            trail = self._trails[i, :n_pts]

            # Only show the consecutive run of finite positions starting from
            # the head (slot 0 = newest).  Skipping non-finite rows would
            # connect non-adjacent points and create spikes.
            if not np.isfinite(trail).all():
                finite_mask = np.isfinite(trail).all(axis=1)
                bad_indices = np.where(~finite_mask)[0]
                cutoff = bad_indices[0] if len(bad_indices) else n_pts
                if cutoff < 2:
                    self._curves[i].setData([], [])
                    self._heads[i].setData([], [])
                    continue
                trail = trail[:cutoff]

            self._curves[i].setData(x=trail[:, 0], y=trail[:, 1])
            self._heads[i].setData(x=[trail[0, 0]], y=[trail[0, 1]])
