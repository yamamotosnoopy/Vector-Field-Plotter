from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from PyQt6.QtCore import QTimer

from core.engine import SimulationEngine
from plotter import VectorFieldPlotter


@dataclass
class _Traj:
    f_ode: Callable
    t: float
    z: np.ndarray
    history: list = field(default_factory=list)
    idx: int = 0
    active: bool = True


class Animator:
    TIMER_MS       = 30
    DT             = 0.02
    MAX_HISTORY    = 2000
    DIVERGE_THRESH = 1e6
    DEFAULT_STEPS  = 5

    def __init__(self, plotter: VectorFieldPlotter, engine: SimulationEngine) -> None:
        self._plotter = plotter
        self._engine  = engine
        self._trajs: list[_Traj] = []
        self._steps_per_tick = self.DEFAULT_STEPS

        self._timer = QTimer()
        self._timer.setInterval(self.TIMER_MS)
        self._timer.timeout.connect(self._tick)

    def set_speed(self, steps: int) -> None:
        self._steps_per_tick = max(1, steps)

    def add(self, f_ode: Callable, z0: np.ndarray) -> None:
        idx = self._plotter.add_trajectory()
        self._trajs.append(_Traj(f_ode=f_ode, t=0.0, z=z0.copy(), history=[z0.copy()], idx=idx))
        if not self._timer.isActive():
            self._timer.start()

    def clear(self) -> None:
        self._timer.stop()
        self._trajs.clear()
        self._plotter.clear_trajectories()

    def _tick(self) -> None:
        any_active = False
        for traj in self._trajs:
            if not traj.active:
                continue
            any_active = True
            for _ in range(self._steps_per_tick):
                try:
                    z_new = SimulationEngine.step_rk4(traj.f_ode, traj.t, traj.z, self.DT)
                except Exception:
                    traj.active = False
                    break
                if not np.all(np.isfinite(z_new)) or np.linalg.norm(z_new) > self.DIVERGE_THRESH:
                    traj.active = False
                    break
                traj.z  = z_new
                traj.t += self.DT
                traj.history.append(z_new)

            if len(traj.history) > self.MAX_HISTORY:
                traj.history = traj.history[-self.MAX_HISTORY:]

            self._plotter.update_trajectory(traj.idx, np.array(traj.history, dtype=np.float64))

        if not any_active and self._trajs:
            self._timer.stop()
