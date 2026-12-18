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

## 3D Asset Preparation Tools (`tools/`)

These scripts analyze imported/downloaded `.glb`/glTF 3D scenes (trees, rocks, buildings, terrain) and convert them into compact bit-packed voxel representations and `float16` heightmaps so collision checking and path planning stay light on memory:

- **Inspect an outdoor `.glb` scene** (material breakdown, triangle counts, bounds without decoding textures):
  ```bash
  python -I tools/import_scene.py path/to/scene.glb --info
  ```
- **Convert a large outdoor scene into bit-packed voxel grids** (`solid.npy`, `foliage.npy`, `ground.npy`, `meta.json`, `preview.png`, scaling voxel pitch automatically under `--max-voxels`):
  ```bash
  python -I tools/import_scene.py path/to/scene.glb --out arenas/my_scene
  ```
- **Convert a smaller indoor mesh** (floor/ceiling alignment, passage-width floorplan, bit-packed `.npz` grid):
  ```bash
  python -I tools/import_mesh.py path/to/model.glb --out arenas/my_room
  ```
- **Segment individual objects** (`objects.npy` and `objects.json` from a converted voxel folder):
  ```bash
  python tools/label_objects.py arenas/my_scene
  ```

`VoxelGrid` in `sim/world3d.py` reads these converted folders using memory-mapped arrays (`mmap_mode="r"`).

## Third-Party Notices

This project bundles Three.js modules and OrbitControls / Line2 addons in `viewer/vendor/` under the MIT License; see `viewer/vendor/LICENSE-three.txt`.

