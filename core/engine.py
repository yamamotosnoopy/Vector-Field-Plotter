from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class FieldGrid:
    """2D vector field evaluated on a regular grid."""
    coords: np.ndarray      # (N, 2) — (x, y) sample positions
    vectors: np.ndarray     # (N, 2) — (dx/dt, dy/dt) at each point
    magnitudes: np.ndarray  # (N,)   — ‖vector‖ per point


class SimulationEngine:
    def __init__(self, grid_size: int = 26) -> None:
        self.grid_size = grid_size

    def compute_field(
        self,
        f: Callable,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        grid_size: Optional[int] = None,
    ) -> FieldGrid:
        gs = grid_size or self.grid_size
        X, Y = np.meshgrid(
            np.linspace(x_bounds[0], x_bounds[1], gs),
            np.linspace(y_bounds[0], y_bounds[1], gs),
        )
        pts = np.column_stack([X.ravel(), Y.ravel()])
        vecs = np.array([f(0.0, p) for p in pts])
        mags = np.linalg.norm(vecs, axis=1)
        return FieldGrid(coords=pts, vectors=vecs, magnitudes=mags)

    _MAX_STEP = 0.5  # max data-units per RK4 step for click-traces

    @staticmethod
    def step_rk4(f: Callable, t: float, z: np.ndarray, dt: float) -> np.ndarray:
        k1 = f(t, z)
        speed = float(np.linalg.norm(k1))
        if speed > 1.0:
            dt = min(dt, SimulationEngine._MAX_STEP / speed)
        k2 = f(t + dt / 2, z + dt / 2 * k1)
        k3 = f(t + dt / 2, z + dt / 2 * k2)
        k4 = f(t + dt, z + dt * k3)
        return z + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
