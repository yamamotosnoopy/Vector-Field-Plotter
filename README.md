# Phase Portrait Plotter

An interactive desktop app for visualizing 2D dynamical systems. Plot vector fields, trace trajectories, find equilibria, and watch the flow come alive — all in real time.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyQt6](https://img.shields.io/badge/PyQt6-6.x-green) ![pyqtgraph](https://img.shields.io/badge/pyqtgraph-0.14-orange)

## Features

- **Vector field rendering** — color-coded arrows scaled by magnitude, updates live on zoom/pan
- **Interactive trajectories** — click anywhere on the canvas to trace a trajectory from that point
- **Particle flow** — background particles stream through the field showing global flow behavior; adjustable count via slider
- **Nullclines** — toggle dx/dt = 0 (red) and dy/dt = 0 (blue) curves
- **Equilibria detection** — numerically finds fixed points and classifies their stability (stable/unstable node, stable/unstable spiral, saddle, center)
- **Parameter sliders** — define named parameters and adjust them live without retyping expressions
- **Infinite canvas** — zoom and pan freely; the field recomputes for any region
- **Axis renaming** — click an axis label on the plot to rename it

## Screenshots

> _Add screenshots here_
<img width="1470" height="956" alt="Screenshot 2026-07-07 at 23 57 01" src="https://github.com/user-attachments/assets/92173298-3227-4ec6-81f5-a4342b7bd184" />
<img width="1470" height="956" alt="Screenshot 2026-07-07 at 23 55 38" src="https://github.com/user-attachments/assets/0f44391a-7a59-4b45-b590-063acfbc6a1f" />

## Installation

```bash
git clone https://github.com/yamamotosnoopy/Vector_Field_Plotter.git
cd Vector-Field-Plotter
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Usage

### Expression mode

Type any Python/numpy math expression into the `ẋ =` and `ẏ =` fields and press **APPLY** (or Enter).

```
ẋ = -y
ẏ = x
```

```
ẋ = x*(1 - x) - x*y
ẏ = y*(x - 0.5)
```

Available functions: `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `pi`, `e` — and anything from `numpy` via `np.*`.

### Controls

| Control | Action |
|---|---|
| Click canvas | Start a new trajectory from that point |
| Scroll / pinch | Zoom in/out (field updates on release) |
| Click & drag | Pan |
| Click axis label | Rename the axis |
| **APPLY** | Recompute field with current expressions and bounds |
| **CLEAR** | Remove all traced trajectories |
| **FLOW** | Toggle background particle flow |
| Particle slider | Adjust number of flow particles (10 – 400) |
| **ANALYSIS ▶** | Open analysis panel |

### Analysis panel

- **NULLCLINES** — toggle nullcline curves
- **EQUILIBRIA** — detect and display fixed points with stability classification:
  - 🟢 Filled circle — stable node / spiral
  - 🔴 Filled circle — unstable node / spiral  
  - 🟡 × — saddle
  - 🟣 ◆ — center
  - Spirals have a thin white ring to distinguish them from nodes
- **PARAMETERS** — add named parameters (name, min, max, default) that appear as live sliders and are available in your expressions

## Example Systems

| Name | ẋ | ẏ |
|---|---|---|
| Harmonic oscillator | `-y` | `x` |
| Lotka–Volterra | `x*(2 - y)` | `y*(x - 1)` |
| Van der Pol | `y` | `(1 - x**2)*y - x` |
| Duffing | `y` | `x - x**3 - 0.1*y` |
| Complex quadratic | `x**2 - y**2` | `2*x*y` |

## Requirements

- Python 3.10+
- PyQt6
- pyqtgraph
- numpy

See `requirements.txt` for pinned versions.

## License

MIT
