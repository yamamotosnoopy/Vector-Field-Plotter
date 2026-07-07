"""Equilibrium detection and stability classification for 2D dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

_EPS_J   = 1e-6   # Jacobian finite-difference step
_EPS_F   = 1e-9   # convergence tolerance on |f(z)|
_EPS_DUP = 4e-3   # deduplication radius
MAX_EQ   = 24     # max equilibria rendered (prevents flooding on line-of-eq. systems)

STABILITY_LABELS = {
    "stable_node":     "stable node",
    "unstable_node":   "unstable node",
    "stable_spiral":   "stable spiral",
    "unstable_spiral": "unstable spiral",
    "saddle":          "saddle",
    "center":          "center",
    "degenerate":      "degenerate",
}

STABILITY_COLORS = {
    "stable_node":     "#5ad98a",
    "unstable_node":   "#e06868",
    "stable_spiral":   "#5ad98a",
    "unstable_spiral": "#e06868",
    "saddle":          "#d4a84b",
    "center":          "#a080d8",
    "degenerate":      "#707070",
}


@dataclass
class Equilibrium:
    z: np.ndarray
    stability: str
    eigenvalues: np.ndarray


def _jac(f: Callable, z: np.ndarray) -> np.ndarray:
    f0 = f(0.0, z)
    c0 = (f(0.0, z + np.array([_EPS_J, 0.0])) - f0) / _EPS_J
    c1 = (f(0.0, z + np.array([0.0, _EPS_J])) - f0) / _EPS_J
    return np.column_stack([c0, c1])


def _newton(f: Callable, z0: np.ndarray) -> Optional[np.ndarray]:
    z = z0.copy()
    for _ in range(30):
        fz = f(0.0, z)
        if np.linalg.norm(fz) < _EPS_F:
            return z
        try:
            dz = np.linalg.solve(_jac(f, z), -fz)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(dz).all():
            return None
        z = z + dz
    return z if np.linalg.norm(f(0.0, z)) < 1e-7 else None


def _classify(eigs: np.ndarray) -> str:
    l1, l2 = eigs
    is_complex = abs(l1.imag) > 1e-8 or abs(l2.imag) > 1e-8
    if is_complex:
        re = (l1.real + l2.real) / 2.0
        scale = max(1.0, abs(l1))
        if abs(re) < 1e-6 * scale:
            return "center"
        return "stable_spiral" if re < 0 else "unstable_spiral"
    r1, r2 = l1.real, l2.real
    if abs(r1) < 1e-8 or abs(r2) < 1e-8:
        return "degenerate"
    if r1 * r2 < 0:
        return "saddle"
    return "stable_node" if r1 < 0 else "unstable_node"


def find_equilibria(
    f: Callable,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    resolution: int = 100,
) -> list[Equilibrium]:
    n = resolution
    xs = np.linspace(x_bounds[0], x_bounds[1], n)
    ys = np.linspace(y_bounds[0], y_bounds[1], n)
    X, Y = np.meshgrid(xs, ys)
    pts  = np.column_stack([X.ravel(), Y.ravel()])
    vecs = np.array([f(0.0, p) for p in pts])
    dx = vecs[:, 0].reshape(n, n)
    dy = vecs[:, 1].reshape(n, n)

    # Cells where both dx and dy span zero (handles equilibria on grid lines).
    def _has_sign_change(arr: np.ndarray) -> np.ndarray:
        a, b, c, d = arr[:-1, :-1], arr[:-1, 1:], arr[1:, :-1], arr[1:, 1:]
        mn = np.minimum(np.minimum(a, b), np.minimum(c, d))
        mx = np.maximum(np.maximum(a, b), np.maximum(c, d))
        return (mn <= 0) & (mx >= 0) & (mn < mx)

    mask = _has_sign_change(dx) & _has_sign_change(dy)
    js, is_ = np.where(mask)

    found: list[Equilibrium] = []
    seen:  list[np.ndarray]  = []

    for j, i in zip(js, is_):
        z0 = np.array([(xs[i] + xs[i + 1]) / 2.0, (ys[j] + ys[j + 1]) / 2.0])
        z = _newton(f, z0)
        if z is None:
            continue
        if not (x_bounds[0] <= z[0] <= x_bounds[1] and
                y_bounds[0] <= z[1] <= y_bounds[1]):
            continue
        if any(np.linalg.norm(z - s) < _EPS_DUP for s in seen):
            continue
        seen.append(z)

        try:
            eigs = np.linalg.eigvals(_jac(f, z))
            stab = _classify(eigs)
        except Exception:
            eigs = np.array([0j, 0j])
            stab = "degenerate"

        found.append(Equilibrium(z=z, stability=stab, eigenvalues=eigs))
        if len(found) >= MAX_EQ * 4:
            # Early exit: system likely has infinitely many equilibria (e.g. a line).
            # Evenly subsample before returning.
            break

    # If more than 2 degenerate equilibria were found, they form a non-isolated
    # continuum (line/curve of equilibria). Drop them — they're redundant with
    # nullclines and clutter the plot.
    degens = [e for e in found if e.stability == "degenerate"]
    if len(degens) > 2:
        found = [e for e in found if e.stability != "degenerate"]

    if len(found) > MAX_EQ:
        step = len(found) / MAX_EQ
        found = [found[int(i * step)] for i in range(MAX_EQ)]

    return found
