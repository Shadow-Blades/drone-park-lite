"""End-to-end verification tests for the public Drone Park Lite release."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

import quad_view
from sim.doodle import PACES
from sim.execute import Flight
from sim.paths import list_paths, load_path
from sim.prepare import prepare
from sim.quad_flight import WORLDS, FlightConfig, QuadFlightEnv


ROOT = Path(__file__).resolve().parent.parent
SHOWCASE_ROUTES = (
    "arch loops",
    "bridge corkscrew",
    "container weave",
    "dive gate drop",
    "pipe rack thread",
    "pole slalom",
)


def _http_json(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    req = Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_public_scope_and_excluded_files_absent():
    assert WORLDS == ("fpv_park",)
    assert tuple(PACES.keys()) == ("fastest", "drawn")

    excluded = [
        "sim/acro.py",
        "sim/around.py",
        "sim/feasible.py",
        "sim/learned.py",
        "sim/skill_school.py",
        "sim/pace.py",
        "sim/real.py",
        "sim/ftc.py",
        "sim/actuators.py",
        "sim/hold.py",
        "sim/search.py",
        "sim/formation.py",
        "sim/comms.py",
        "sim/findme",
        "sim/pilots.py",
        "sim/blackbox.py",
        "sim/arena.py",
        "live_view.py",
        "replay_api.py",
        "onboard",
        "assets",
        "arenas",
        "runs",
        "champions",
        "recordings",
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "HARDWARE.md",
        "PHYSICS.md",
        "outreach",
    ]
    for rel in excluded:
        assert not (ROOT / rel).exists(), f"excluded path present: {rel}"


def test_showcase_routes_inventory():
    listed = sorted(p["name"] for p in list_paths("fpv_park"))
    assert listed == sorted(SHOWCASE_ROUTES)


@pytest.mark.parametrize("name", SHOWCASE_ROUTES)
def test_showcase_route_prepares_and_flies_cleanly(name: str):
    env = QuadFlightEnv(FlightConfig(), worlds=("fpv_park",))
    spec = load_path("fpv_park", name)
    env.reset(seed=int(spec["seed"]), options={"world": "fpv_park"})

    for restrictions in ({}, {"drawn_speeds": True}):
        prep = prepare(env.world, spec, restrictions)
        assert prep.ok, f"{name} failed checks for {restrictions}: {prep.checks}"

    prep = prepare(env.world, spec, {})
    rep = Flight(env, prep.spec, prep.F, prep.plan, watch=True).run()
    assert rep["ok"] is True, f"{name} failed flight: {rep}"
    assert rep["result"] == "path done"
    assert rep["brakes"] == 0


def test_fly_html_javascript_syntax():
    node = shutil.which("node")
    assert node is not None, "node executable is required to validate fly.html script"
    html = (ROOT / "viewer" / "fly.html").read_text(encoding="utf-8")
    m = re.search(r'<script type="module">(.*?)</script>', html, re.S)
    assert m is not None
    with tempfile.NamedTemporaryFile(suffix=".mjs", mode="w", encoding="utf-8") as tmp:
        tmp.write(m.group(1))
        tmp.flush()
        proc = subprocess.run([node, "--check", tmp.name], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_viewer_http_and_sse_server():
    hub = quad_view.Hub()
    flyer = quad_view.Flyer(hub)
    flyer.start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), quad_view.make_handler(hub, flyer))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        with urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert 'const MAIN_PATH = "arch loops"' in body
            assert "/tools" not in body

        with urlopen(f"{base}/icon.svg", timeout=5) as resp:
            assert resp.status == 200
            assert "image/svg+xml" in resp.headers.get("Content-Type", "")

        with urlopen(f"{base}/vendor/LICENSE-three.txt", timeout=5) as resp:
            assert resp.status == 200
            assert "MIT License" in resp.read().decode("utf-8")

        status, err = _http_json(f"{base}/vendor/../fly.html")
        assert status == 404

        status, paths_doc = _http_json(f"{base}/paths?world=fpv_park")
        assert status == 200
        assert sorted(p["name"] for p in paths_doc["paths"]) == sorted(SHOWCASE_ROUTES)

        status, path_doc = _http_json(f"{base}/path?world=fpv_park&name={quote('arch loops')}")
        assert status == 200
        assert path_doc["name"] == "arch loops"

        for restrictions in ({}, {"drawn_speeds": True}):
            status, prep = _http_json(
                f"{base}/prepare",
                {"world": "fpv_park", "name": "arch loops", "restrictions": restrictions},
            )
            assert status == 200, prep
            assert prep["ok"] is True
            assert len(prep["line"]) > 10
            assert prep["length_m"] > 0 and prep["time_s"] > 0

        # Connect SSE, read sticky world & state, then start and stop a flight
        with urlopen(f"{base}/events", timeout=5) as sse:
            seen_events = set()
            for _ in range(30):
                line = sse.readline().decode("utf-8").strip()
                if line.startswith("event:"):
                    seen_events.add(line.split(":", 1)[1].strip())
                    if {"world", "state"}.issubset(seen_events):
                        break
            assert {"world", "state"}.issubset(seen_events)

        status, speed_doc = _http_json(f"{base}/speed?x=4")
        assert status == 200
        assert speed_doc["speed"] == 4.0

        status, pause_doc = _http_json(f"{base}/pause?on=1")
        assert status == 200 and pause_doc["paused"] is True
        status, pause_doc = _http_json(f"{base}/pause?on=0")
        assert status == 200 and pause_doc["paused"] is False

        status, fly_doc = _http_json(
            f"{base}/fly_path",
            {"world": "fpv_park", "name": "arch loops", "restrictions": {}},
        )
        assert status == 200 and fly_doc["ok"] is True

        status, stop_doc = _http_json(f"{base}/stop_path")
        assert status == 200 and stop_doc["ok"] is True
    finally:
        flyer.stop()
        hub.close()
        server.shutdown()
        server.server_close()

