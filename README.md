# Drone Park Lite

A lightweight quadrotor flight simulator and Three.js 3D viewer focused on upright waypoint navigation and smooth path-following inside the FPV Drone Park.

## Features

- **6-DoF quadrotor physics** (`sim/quad.py`, `sim/body.py`, `sim/air.py`): Rigid-body dynamics, motor lag, aerodynamic drag, and wind profiles.
- **Upright flight controller** (`sim/controller.py`): Cascaded attitude and angular-rate PID control with tilt-limited acceleration commands.
- **3D park & sensor simulation** (`sim/fpv_park.py`, `sim/world3d.py`, `sim/sensors.py`, `sim/memory.py`): Analytical boxes, arches, frames, containers, pipes, cables, and raycast range/depth sensing inside `QuadFlightEnv` (`sim/quad_flight.py`).
- **Path fitting & safety monitoring** (`sim/doodle.py`, `sim/prepare.py`, `sim/monitor.py`, `sim/execute.py`, `sim/path_score.py`): Smooth Catmull-Rom interpolation, collision-free obstacle routing, velocity scheduling (`Auto` fastest upright pace and `As drawn` waypoint pace), and live obstacle lookahead monitoring.
- **Interactive 3D viewer** (`quad_view.py`, `viewer/fly.html`): Real-time Three.js visualization over Server-Sent Events (`EventSource`) with Orbit, Chase, FPV, and Around cameras plus 6 ready-to-fly showcase routes in `paths/fpv_park/`.

## Showcase Routes

Located in `paths/fpv_park/`:

- `arch loops`
- `bridge corkscrew`
- `container weave`
- `dive gate drop`
- `pipe rack thread`
- `pole slalom`

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python quad_view.py
```

By default the server binds to `http://127.0.0.1:8765/` and opens your default browser. Pass `--no-browser` or `--port 0` to customize:

```bash
python quad_view.py --port 8765 --no-browser
```

## Running Tests

```bash
pytest -q
```

## Third-Party Notices

This project bundles Three.js modules and OrbitControls / Line2 addons in `viewer/vendor/` under the MIT License; see `viewer/vendor/LICENSE-three.txt`.

