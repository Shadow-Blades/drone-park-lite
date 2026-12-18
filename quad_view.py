"""3D Drone Park live viewer and simulator server (upright waypoint/path following).

Serves the Three.js viewer (`viewer/fly.html`) and streams live drone physics over SSE
while planning and executing collision-free routes in the FPV Drone Park (`fpv_park`).
"""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

from sim.doodle import flight_code, flown
from sim.execute import Flight
from sim.paths import list_paths, load_path
from sim.prepare import prepare
from sim.quad_flight import WORLDS, FlightConfig, QuadFlightEnv
from sim.restrictions import Restrictions


ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / "viewer"
VENDOR = VIEWER / "vendor"
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


class Hub:
    """Thread-safe Server-Sent Events broadcast hub with sticky initial state."""

    def __init__(self):
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        self._sticky: dict[str, str] = {}

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._clients.append(q)
            for event, raw in self._sticky.items():
                q.put_nowait((event, raw))
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def publish(self, event: str, data: dict, sticky: bool = False) -> None:
        raw = json.dumps(data)
        with self._lock:
            if sticky:
                self._sticky[event] = raw
            clients = list(self._clients)
        for q in clients:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait((event, raw))
            except (queue.Full, queue.Empty):
                pass


def resting(env: QuadFlightEnv) -> dict:
    """Build a stationary resting state payload for the idle drone."""
    snap = env.snapshot()
    snap["vel"] = [0.0, 0.0, 0.0]
    snap["speed"] = 0.0
    snap["rotor"] = [0.0, 0.0, 0.0, 0.0]
    snap["motor_cmd"] = [0.0, 0.0, 0.0, 0.0]
    snap["state"] = "waiting on pad"
    return snap


def _short_notes(notes: list[str], limit: int = 3) -> list[str]:
    clean = [str(n).strip() for n in notes if str(n).strip()]
    return clean[:limit]


class Flyer(threading.Thread):
    """Background simulation worker managing preparation cache and path flights."""

    def __init__(self, hub: Hub, world: str = WORLDS[0]):
        super().__init__(daemon=True)
        self.hub = hub
        self.world = world
        self.env = QuadFlightEnv(FlightConfig(), worlds=(world,))
        self.paused = False
        self.speed = 1.0
        self.stop_requested = False
        self._stop_event = threading.Event()
        self._pause_cond = threading.Condition()
        self._lock = threading.Lock()
        self._path_job: tuple[dict, dict | None] | None = None
        self._cache: dict[str, object] = {}
        self._idle_shown = False

    def stop(self) -> None:
        self._stop_event.set()
        self.stop_requested = True
        self.set_paused(False)

    def set_paused(self, on: bool) -> None:
        with self._pause_cond:
            self.paused = bool(on)
            self._pause_cond.notify_all()

    def request_stop_flight(self) -> None:
        self.stop_requested = True
        self.set_paused(False)

    def set_speed(self, mult: float) -> float:
        self.speed = float(min(max(mult, 0.25), 16.0))
        return self.speed

    def queue_flight(self, spec: dict, restrictions: dict | None = None) -> dict:
        prep = self.prepare_line(spec, restrictions)
        if not prep.ok:
            bad = "; ".join(words for _, ok, words in prep.checks if not ok)
            return {"error": bad or "route failed safety checks"}
        with self._lock:
            self._path_job = (spec, restrictions)
        self.stop_requested = False
        self.set_paused(False)
        return {"ok": True, "name": spec["name"]}

    def line_key(self, spec: dict, restrictions: dict | None) -> str:
        r = Restrictions.parse(restrictions).to_dict()
        payload = [
            spec.get("world"),
            int(spec.get("seed", 0)),
            spec.get("points", []),
            r,
            flight_code(),
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def prepare_line(self, spec: dict, restrictions: dict | None = None):
        key = self.line_key(spec, restrictions)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        world_name = spec.get("world", self.world)
        if world_name not in WORLDS:
            raise ValueError(f"unsupported world: {world_name}")
        env = QuadFlightEnv(FlightConfig(), worlds=(world_name,))
        env.reset(seed=int(spec.get("seed", 0)), options={"world": world_name})
        prep = prepare(env.world, spec, restrictions=restrictions)
        with self._lock:
            if len(self._cache) >= 24:
                self._cache.clear()
            self._cache[key] = prep
        return prep

    def ready_words(self, prep) -> str:
        if prep.ok:
            p = prep.plan
            return f"Ready · {p.length:.0f} m · about {p.time:.0f} s · up to {float(p.v.max()) * 3.6:.0f} km/h"
        bad = [words for _, ok, words in prep.checks if not ok]
        return f"Not flyable: {'; '.join(bad)}"

    def wait_if_paused(self) -> None:
        with self._pause_cond:
            while self.paused and not self._stop_event.is_set() and not self.stop_requested:
                self._pause_cond.wait(timeout=0.1)

    def park_idle(self) -> None:
        if not self._idle_shown:
            self.env.reset(seed=0, options={"world": self.world})
            self.hub.publish(
                "world",
                {**self.env.world_payload(), "seed": 0, "flight": "", "pilot": ""},
                sticky=True,
            )
            self.hub.publish("state", resting(self.env), sticky=True)
            self._idle_shown = True
        self._stop_event.wait(0.15)

    def fly_prepared(self, spec: dict, prep) -> dict:
        env = self.env
        flight = Flight(env, prep.spec, prep.F, prep.plan, watch=True)
        seed = int(spec.get("seed", 0))
        self.hub.publish(
            "world",
            {**env.world_payload(), "seed": seed, "flight": spec["name"], "pilot": "path pilot"},
            sticky=True,
        )
        notes = _short_notes(prep.F.notes)
        if notes:
            self.hub.publish("pathmsg", {"text": " · ".join(notes), "warn": False})

        self.stop_requested = False
        dt = env.cfg.dt
        t_next = time.monotonic()

        while not self._stop_event.is_set():
            if self.paused:
                self.wait_if_paused()
                t_next = time.monotonic()

            with self._lock:
                superseded = self._path_job is not None
            if self.stop_requested or superseded:
                flight.result = "stopped"
                break

            flight.step()
            pilot = flight.pilot
            mon = flight.monitor
            off = mon.off if mon is not None else flight.score.off
            snap = env.snapshot()
            snap["path"] = {
                "name": spec["name"],
                "along_m": round(float(pilot.s), 1),
                "length_m": round(float(prep.plan.length), 1),
                "off_m": round(float(off), 2),
                "score": round(float(flight.score.total), 1),
                "state": pilot.state,
            }
            snap["parts"] = {k: round(float(v), 2) for k, v in flight.score.parts.items()}
            if mon is not None and mon.stop_at is not None and mon.why:
                snap["note"] = mon.why
            self.hub.publish("state", snap, sticky=True)

            if flight.over:
                break

            t_next += dt / self.speed
            delay = t_next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.monotonic()

        rep = flight.report()
        result = flight.result or rep["result"] or "stopped"
        end_payload = {
            "result": result,
            "ok": result == "path done",
            "time": round(float(env.t), 1),
            "along_m": round(float(rep["along"]), 1),
            "top_speed": round(float(rep["top_speed"]), 2),
            "off_m": round(float(rep["off_max"]), 2),
            "path": spec["name"],
            "world": spec["world"],
            "wind": rep["wind"],
            "seed": seed,
        }
        self.hub.publish("end", end_payload)
        return end_payload

    def run(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                job = self._path_job
                self._path_job = None
            if job is None:
                self.park_idle()
                continue
            spec, restrictions = job
            try:
                prep = self.prepare_line(spec, restrictions)
                self.fly_prepared(spec, prep)
            except Exception as exc:
                self.hub.publish("pathmsg", {"text": f"Flight error: {exc}", "warn": True})


def make_handler(hub: Hub, flyer: Flyer):
    """Create the HTTP/SSE request handler bound to hub and flyer."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def send_bytes(self, body: bytes, ctype: str, status: int = HTTPStatus.OK, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
            self.send_bytes(json.dumps(obj).encode("utf-8"), MIME_TYPES[".json"], status=status)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            if length > 2_000_000:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected JSON object")
            return data

        def _load_spec(self, body: dict) -> dict:
            world = str(body.get("world") or flyer.world)
            if world not in WORLDS:
                raise ValueError(f"unsupported world: {world}")
            name = body.get("name")
            if not name:
                raise ValueError("missing route name")
            return load_path(world, str(name))

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if url.path not in ("/prepare", "/fly_path"):
                self.send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                body = self._read_json()
                spec = self._load_spec(body)
                restrictions = body.get("restrictions")
                if url.path == "/prepare":
                    prep = flyer.prepare_line(spec, restrictions)
                    pts, _ = flown(prep.F)
                    out = prep.summary()
                    out["line"] = pts
                    out["words"] = flyer.ready_words(prep)
                    self.send_json(out)
                    return
                res = flyer.queue_flight(spec, restrictions)
                self.send_json(res)
            except FileNotFoundError:
                self.send_json({"error": "route not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            qs = parse_qs(url.query)

            if url.path in ("/", "/index.html"):
                f = VIEWER / "fly.html"
                self.send_bytes(f.read_bytes(), MIME_TYPES[".html"])
                return

            if url.path in ("/icon.svg", "/favicon.ico"):
                f = VIEWER / "icon.svg"
                self.send_bytes(f.read_bytes(), MIME_TYPES[".svg"], cache=True)
                return

            if url.path.startswith("/vendor/"):
                rel = url.path[len("/vendor/"):]
                target = (VENDOR / rel).resolve()
                vendor_root = VENDOR.resolve()
                if vendor_root not in target.parents or not target.is_file():
                    self.send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                ctype = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self.send_bytes(target.read_bytes(), ctype, cache=True)
                return

            if url.path == "/paths":
                world = qs.get("world", [flyer.world])[0]
                if world not in WORLDS:
                    self.send_json({"error": f"unsupported world: {world}"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"world": world, "paths": list_paths(world)})
                return

            if url.path == "/path":
                world = qs.get("world", [flyer.world])[0]
                name = qs.get("name", [""])[0]
                if world not in WORLDS or not name:
                    self.send_json({"error": "missing world or name"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self.send_json(load_path(world, name))
                except FileNotFoundError:
                    self.send_json({"error": "route not found"}, status=HTTPStatus.NOT_FOUND)
                return

            if url.path == "/pause":
                on = qs.get("on", ["1"])[0] in ("1", "true", "yes")
                flyer.set_paused(on)
                self.send_json({"paused": flyer.paused})
                return

            if url.path == "/stop_path":
                flyer.request_stop_flight()
                self.send_json({"ok": True})
                return

            if url.path == "/speed":
                try:
                    x = float(qs.get("x", ["1"])[0])
                except ValueError:
                    x = 1.0
                self.send_json({"speed": flyer.set_speed(x)})
                return

            if url.path == "/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = hub.subscribe()
                try:
                    self.wfile.write(b"retry: 1000\n\n")
                    self.wfile.flush()
                    while not flyer._stop_event.is_set():
                        try:
                            item = q.get(timeout=5.0)
                            if item is None:
                                break
                            event, raw = item
                            msg = f"event: {event}\ndata: {raw}\n\n".encode("utf-8")
                        except queue.Empty:
                            msg = b": keepalive\n\n"
                        self.wfile.write(msg)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.unsubscribe(q)
                return

            self.send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the 3D Drone Park simulator viewer.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a web browser automatically")
    args = parser.parse_args(argv)

    hub = Hub()
    flyer = Flyer(hub)
    flyer.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(hub, flyer))
    server.daemon_threads = True
    url = f"http://{args.host}:{server.server_port}/"
    print(f"Drone Park viewer listening at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        flyer.stop()
        hub.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
