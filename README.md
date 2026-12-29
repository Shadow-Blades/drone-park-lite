# Drone Park Lite

A lightweight 6-DoF quadrotor flight simulator, upright path-planning and control stack, and interactive Three.js 3D viewer set inside an obstacle-rich FPV Drone Park, along with offline tools for converting external `.glb` 3D scenes into compact voxel representations.

## Overview

Drone Park Lite focuses on clean, collision-free upright navigation and real-time visualization:

- **6-DoF Rigid-Body Physics (`500 Hz`)**: Individual motor spin-up/down lag, rotor drag, air drag, ground cushion, and turbulent wind gusts ([`sim/quad.py`](sim/quad.py), [`sim/body.py`](sim/body.py), [`sim/air.py`](sim/air.py)).
- **Upright Flight Controller (`20 Hz` guidance)**: Cascaded attitude and angular-rate PID control with tilt-limited acceleration commands ([`sim/controller.py`](sim/controller.py), [`sim/safety.py`](sim/safety.py)).
- **Gymnasium Environment & Sensors**: `QuadFlightEnv` simulates the `fpv_park` arena (`OBS_DIM = 463`) with 3D LiDAR rays, 6-face ToF sensors, depth camera sectors, downward/forward sonar, and spatial ground memory ([`sim/quad_flight.py`](sim/quad_flight.py), [`sim/fpv_park.py`](sim/fpv_park.py), [`sim/world3d.py`](sim/world3d.py), [`sim/sensors.py`](sim/sensors.py), [`sim/memory.py`](sim/memory.py)).
- **Path Fitting & Execution**: Catmull-Rom spline resampling, obstacle clearance pushing and Dijkstra detours around solid geometry, velocity scheduling (`FastPlan` / `SpeedPlan`), lookahead braking (`SafetyMonitor`), and flight scoring ([`sim/doodle.py`](sim/doodle.py), [`sim/prepare.py`](sim/prepare.py), [`sim/monitor.py`](sim/monitor.py), [`sim/execute.py`](sim/execute.py), [`sim/path_score.py`](sim/path_score.py)).
- **Live 3D Web Viewer**: Self-contained HTTP + Server-Sent Events server (`quad_view.py`) paired with a Three.js viewer (`viewer/fly.html`).
- **3D Asset Preparation Tools**: Offline utilities (`tools/`) to analyze downloaded `.glb`/glTF scenes and convert trees, rocks, terrain, and indoor structures into bit-packed voxel grids and `float16` heightmaps.

---

## Requirements

- **Python**: `3.10+`
- **Python packages**: Listed in `requirements.txt` (`numpy`, `scipy`, `gymnasium`, `pillow`, `scikit-image`, `trimesh`, `pytest`)
- **Node.js** *(for test suite)*: Used by `tests/test_drone_park_lite.py` to syntax-check the viewer module script via `node --check`.

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python quad_view.py
```

By default the server binds to `http://127.0.0.1:8765/` and opens the viewer in your default browser.

### Server CLI Options

```bash
python quad_view.py --host 127.0.0.1 --port 8765 --no-browser
```

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Host interface to bind |
| `--port` | `8765` | HTTP/SSE port (`0` selects an ephemeral free port) |
| `--no-browser` | off | Skip opening a web browser on startup |

---

## Viewer Controls

Inside [`viewer/fly.html`](viewer/fly.html):

- **Route**: Select any showcase route in `paths/fpv_park/`. Selecting a route prepares the fitted trajectory on the backend (`POST /prepare`) before flight.
- **Fly / Pause / Stop**: Start executing the prepared route, pause/resume simulation steps, or stop early.
- **Camera**: Switch between `Whole park`, `Chase`, `Drone's eye (FPV)`, and `Around the drone`.
- **More (`⋯`) menu**:
  - **Flight pace**: `Auto` (smooth fastest upright pace `{}`) or `As drawn` (`{"drawn_speeds": true}`).
  - **Watch speed**: Playback multiplier (`1×`, `2×`, `4×`).
  - **Route line**: Toggle 3D fitted-path overlay (`Hidden` / `Shown`).

---

## Showcase Routes (`paths/fpv_park/`)

All six showcase routes prepare cleanly under both `Auto` and `As drawn` paces and complete collision-free flights:

| Route | Waypoints | Path Length | Est. Drawn Time | File |
|---|---:|---:|---:|---|
| `arch loops` | 83 | 136.8 m | 38.5 s | [`paths/fpv_park/arch loops.json`](paths/fpv_park/arch%20loops.json) |
| `bridge corkscrew` | 101 | 190.1 m | 52.8 s | [`paths/fpv_park/bridge corkscrew.json`](paths/fpv_park/bridge%20corkscrew.json) |
| `container weave` | 81 | 176.3 m | 55.1 s | [`paths/fpv_park/container weave.json`](paths/fpv_park/container%20weave.json) |
| `dive gate drop` | 49 | 99.3 m | 32.1 s | [`paths/fpv_park/dive gate drop.json`](paths/fpv_park/dive%20gate%20drop.json) |
| `pipe rack thread` | 47 | 99.0 m | 22.1 s | [`paths/fpv_park/pipe rack thread.json`](paths/fpv_park/pipe%20rack%20thread.json) |
| `pole slalom` | 44 | 115.6 m | 55.3 s | [`paths/fpv_park/pole slalom.json`](paths/fpv_park/pole%20slalom.json) |

---

## Python API Usage

You can prepare and simulate routes headlessly without launching the web viewer:

```python
from sim.execute import Flight
from sim.paths import load_path
from sim.prepare import prepare
from sim.quad_flight import FlightConfig, QuadFlightEnv

env = QuadFlightEnv(FlightConfig(), worlds=("fpv_park",))
spec = load_path("fpv_park", "arch loops")
env.reset(seed=int(spec["seed"]), options={"world": "fpv_park"})

prep = prepare(env.world, spec, restrictions={})
assert prep.ok

report = Flight(env, prep.spec, prep.F, prep.plan, watch=True).run()
print(report["result"], round(report["t"], 1), round(report["top_speed"], 2))
```

---

## Viewer HTTP & SSE API

[`quad_view.py`](quad_view.py) exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/`, `/index.html` | Serve [`viewer/fly.html`](viewer/fly.html) |
| `GET` | `/icon.svg`, `/favicon.ico` | Serve [`viewer/icon.svg`](viewer/icon.svg) |
| `GET` | `/vendor/<file>` | Serve bundled Three.js modules and addons |
| `GET` | `/paths?world=fpv_park` | List available routes and summary stats |
| `GET` | `/path?world=fpv_park&name=<route>` | Fetch raw route JSON specification |
| `POST` | `/prepare` | Fit and verify `{world, name, restrictions}`; returns summary and 3D polyline |
| `POST` | `/fly_path` | Queue and start simulating a prepared route |
| `GET` | `/pause?on=1\|0` | Pause or resume live simulation |
| `GET` | `/stop_path` | Stop the active flight |
| `GET` | `/speed?x=<mult>` | Set playback multiplier (`0.25` to `16.0`) |
| `GET` | `/events` | Server-Sent Events stream (`world`, `state`, `pathmsg`, `end`) |

---

## 3D Asset Preparation Tools (`tools/`)

These offline scripts analyze imported `.glb` / glTF models and convert heavy scenes into compact bit-packed voxel grids and heightmaps so simulation memory stays bounded:

1. **Inspect an outdoor `.glb` file** (memory-maps geometry directly without decoding textures or instantiating duplicate meshes):
   ```bash
   python -I tools/import_scene.py path/to/scene.glb --info
   ```
2. **Convert an outdoor scene into bit-packed voxels & terrain heightmap** (auto-adjusts `--pitch` to stay within `--max-voxels`, classifies `solid`, `rock`, `foliage`, `ground`, `skip`, fills closed hollow pockets, and writes `solid.npy`, `foliage.npy`, `ground.npy`, `meta.json`, `preview.png`):
   ```bash
   python -I tools/import_scene.py path/to/scene.glb --out arenas/my_scene
   ```
3. **Convert an indoor mesh into a voxel archive and floorplan** (aligns floor/ceiling, outputs `<out>.npz` + `<out>_floorplan.png`):
   ```bash
   python -I tools/import_mesh.py path/to/model.glb --out arenas/my_room
   ```
4. **Segment individual obstacles in a converted voxel folder** (streams slices to produce `objects.npy` and `objects.json`):
   ```bash
   python tools/label_objects.py arenas/my_scene
   ```

`VoxelGrid` in [`sim/world3d.py`](sim/world3d.py) reads converted folders via memory-mapped arrays (`mmap_mode="r"`). Note that these scripts optimize simulation RAM/collision storage rather than decimating `.glb` meshes for WebGL rendering; the bundled `fpv_park` viewer stays lightweight by rendering procedural geometry and `InstancedMesh` wires directly in Three.js.

---

## Project Structure

```text
.
├── quad_view.py                 # HTTP/SSE simulator server for the 3D viewer
├── requirements.txt             # Python dependencies
├── paths/fpv_park/              # 6 showcase route JSON definitions
├── sim/                         # Physics, controller, park world, planner & safety monitor
├── tests/                       # Pytest suite (unit, flight, viewer API, and asset tools)
├── tools/                       # Offline GLB inspection, voxelization & labeling utilities
└── viewer/
    ├── fly.html                 # Interactive Three.js 3D viewer
    ├── icon.svg                 # App icon
    └── vendor/                  # Vendored Three.js + addons & MIT license
```

---

## Running Tests

Run the full test suite (37 tests covering quadrotor dynamics, upright control, raycasting acceleration, path fitting/scoring, all 6 showcase flights, viewer HTTP/SSE + JavaScript syntax, and the `tools/` asset conversion pipeline):

```bash
pytest -q
```

---

## License

**All Rights Reserved — Source-Available (View & Local Evaluation Only).**

This repository is **not** open source. See [`LICENSE`](LICENSE) for full terms.

- You may view the repository on GitHub and run it unmodified locally solely for private, non-commercial inspection and evaluation.
- Copying, redistribution, modification, derivative works, commercial use, and ML model training without prior written permission are prohibited.
- **Strict No-Weapons / No-Military Prohibition:** Any use, adaptation, integration, or reference for weapons, munitions, armed/autonomous combat systems, targeting/guidance for harm, military/defense activities, or defense contractors is strictly forbidden.

---

## Third-Party Notices

This repository bundles Three.js modules (`three.module.js`) and `OrbitControls` / `Line2` / `BufferGeometryUtils` addons under [`viewer/vendor/`](viewer/vendor/) under the MIT License. See [`viewer/vendor/LICENSE-three.txt`](viewer/vendor/LICENSE-three.txt) for details.
