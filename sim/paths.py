"""The user's drawn paths (DECISIONS 36): a line through the air the drone should follow, drawn in the 3D viewer.

The user: "draw my intended path in 3D ... through the air or through the ground ... a roller coaster of path ...
the drones will try to follow the exact same path ... I will make hovering, I will arrange how much distance".

A path is a list of points the user placed (x east, y north, z up, in m, the world's own frame), each with
    hover_s   seconds to hover there (0 = fly straight through)
    speed     m/s from this point to the next
The drone flies the smooth curve through them: the same centripetal Catmull-Rom curve the viewer draws
(three.js CatmullRomCurve3), so what the user sees is exactly what is flown. A path belongs to one world: its name
and the seed that built it (the trees of a generated forest or maze, the wires everywhere).

Saved as paths/<world>/<name>.json.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

PATHS = Path(__file__).resolve().parent.parent / "paths"
MAX_POINTS = 4000               # a long freehand doodle
PER_SEG = 20                     # curve samples per stretch between two points, as the viewer draws it


def catmull_rom(P, per_seg: int = PER_SEG):
    """Dense points on the centripetal Catmull-Rom curve through P (n, 3), exactly as three.js computes it, and
    for each dense point the stretch (from point i to i + 1) it lies on."""
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if n == 1:
        return P.copy(), np.zeros(1, int)
    out, seg = [], []
    for i in range(n - 1):
        p0 = P[i - 1] if i > 0 else 2 * P[0] - P[1]              # three.js extrapolates past both ends
        p1, p2 = P[i], P[i + 1]
        p3 = P[i + 2] if i + 2 < n else 2 * P[n - 1] - P[n - 2]
        dt0, dt1, dt2 = (float(np.sum((a - b) ** 2)) ** 0.25 for a, b in ((p0, p1), (p1, p2), (p2, p3)))
        if dt1 < 1e-4:
            dt1 = 1.0
        if dt0 < 1e-4:
            dt0 = dt1
        if dt2 < 1e-4:
            dt2 = dt1
        t1 = ((p1 - p0) / dt0 - (p2 - p0) / (dt0 + dt1) + (p2 - p1) / dt1) * dt1
        t2 = ((p2 - p1) / dt1 - (p3 - p1) / (dt1 + dt2) + (p3 - p2) / dt2) * dt1
        c0, c1, c2, c3 = p1, t1, -3 * p1 + 3 * p2 - 2 * t1 - t2, 2 * p1 - 2 * p2 + t1 + t2
        w = np.linspace(0.0, 1.0, per_seg + 1)[: per_seg + (1 if i == n - 2 else 0)][:, None]
        out.append(c0 + c1 * w + c2 * w ** 2 + c3 * w ** 3)
        seg.append(np.full(len(w), i))
    return np.vstack(out), np.concatenate(seg)


class Path3D:
    def __init__(self, points, hover_s=None, speed=None, per_seg: int = PER_SEG):
        self.ctrl = np.asarray(points, float).reshape(-1, 3)
        n = len(self.ctrl)
        self.hover_s = np.zeros(n) if hover_s is None else np.asarray(hover_s, float).reshape(n)
        self.speed = np.full(n, 3.0) if speed is None else np.clip(np.asarray(speed, float).reshape(n), 0.3, 25.0)
        self.pts, self.seg = catmull_rom(self.ctrl, per_seg)
        d = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)])
        self.length = float(self.s[-1])
        self.ctrl_s = np.array([self.s[min(i * per_seg, len(self.s) - 1)] for i in range(n)])

    @classmethod
    def from_spec(cls, spec: dict, per_seg: int = PER_SEG) -> "Path3D":
        pts = spec["points"]
        return cls([[p["x"], p["y"], p["z"]] for p in pts], [p.get("hover_s", 0.0) for p in pts],
                   [p.get("speed", 3.0) for p in pts], per_seg=per_seg)

    def _i(self, s):
        return int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2))

    def point_at(self, s) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = self._i(s)
        L = self.s[i + 1] - self.s[i]
        w = 0.0 if L < 1e-9 else (s - self.s[i]) / L
        return self.pts[i] + w * (self.pts[i + 1] - self.pts[i])

    def tangent_at(self, s) -> np.ndarray:
        i = self._i(float(np.clip(s, 0.0, self.length)))
        d = self.pts[i + 1] - self.pts[i]
        return d / max(np.linalg.norm(d), 1e-9)

    def speed_at(self, s) -> float:
        return float(self.speed[min(int(self.seg[self._i(s)]), len(self.speed) - 1)])

    def project(self, p, s_lo: float = 0.0, s_hi: float = np.inf):
        """The point of the curve nearest p, looking only between s_lo and s_hi along it: (s, distance, point)."""
        p = np.asarray(p, float)
        A, B = self.pts[:-1], self.pts[1:]
        AB = B - A
        L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12)
        u = np.clip(np.einsum("ij,ij->i", p - A, AB) / L2, 0.0, 1.0)
        Q = A + u[:, None] * AB
        sq = self.s[:-1] + u * np.sqrt(L2)
        d = np.linalg.norm(Q - p, axis=1)
        d = np.where((sq >= s_lo - 1e-9) & (sq <= s_hi + 1e-9), d, np.inf)
        k = int(np.argmin(d))
        if not np.isfinite(d[k]):
            k = int(np.argmin(np.abs(sq - np.clip(s_lo, 0, self.length))))
            return float(sq[k]), float(np.linalg.norm(Q[k] - p)), Q[k]
        return float(sq[k]), float(d[k]), Q[k]

    def time_estimate(self) -> float:
        d = np.diff(self.s)
        v = self.speed[np.minimum(self.seg[:-1], len(self.speed) - 1)]
        return float(np.sum(d / v) + self.hover_s.sum())


# ---------- saving ----------
def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]+", "_", str(name)).strip()[:60]
    return s or "path"


def path_file(world: str, name: str) -> Path:
    return PATHS / safe_name(world) / f"{safe_name(name)}.json"


def clean_spec(spec: dict) -> dict:
    """A path as stored: its name, world, seed and points (numbers checked and rounded)."""
    pts = []
    for p in spec["points"]:
        x, y, z = (float(p[k]) for k in ("x", "y", "z"))
        if not all(np.isfinite([x, y, z])):
            raise ValueError("a point is not a number")
        q = {"x": round(x, 3), "y": round(y, 3), "z": round(z, 3),
             "hover_s": round(float(np.clip(float(p.get("hover_s", 0.0)), 0.0, 120.0)), 2),
             "speed": round(float(np.clip(float(p.get("speed", 3.0)), 0.3, 25.0)), 2)}
        look = p.get("look")                     # optional 2D focus point to keep the nose aimed toward
        if isinstance(look, dict):
            lx, ly = float(look["x"]), float(look["y"])
            if np.isfinite(lx) and np.isfinite(ly):
                q["look"] = {"x": round(lx, 3), "y": round(ly, 3)}
        pts.append(q)
    if len(pts) < 2:
        raise ValueError("a path needs at least 2 points")
    if len(pts) > MAX_POINTS:
        raise ValueError(f"at most {MAX_POINTS} points")
    out = {"name": safe_name(spec.get("name", "path")), "world": safe_name(spec["world"]),
           "seed": int(spec["seed"]), "doodle": bool(spec.get("doodle", False)), "points": pts, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    a = spec.get("around")                       # optional curve metadata
    if isinstance(a, dict) and len(json.dumps(a)) < 20000:
        out["around"] = a
    return out


def save_path(spec: dict) -> Path:
    spec = clean_spec(spec)
    f = path_file(spec["world"], spec["name"])
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(spec, indent=1))
    tmp.replace(f)
    return f


def load_path(world: str, name: str) -> dict:
    return json.loads(path_file(world, name).read_text())


def list_paths(world: str) -> list:
    d = PATHS / safe_name(world)
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            spec = json.loads(f.read_text())
            P = Path3D.from_spec(spec)
            out.append({"name": spec["name"], "seed": spec["seed"], "points": len(spec["points"]),
                        "length_m": round(P.length, 1), "time_s": round(P.time_estimate(), 1), "saved": spec.get("saved")})
        except Exception:
            continue
    return out


def check_path(world, spec: dict, clearance: float = 0.3) -> list:
    """What could go wrong flying this path in this world: stretches through or right next to something, points
    above the ceiling or outside the area. Returns warnings, in words."""
    P = Path3D.from_spec(spec)
    out = []
    step = max(1, int(len(P.pts) / max(P.length / 0.25, 1)))
    idx = np.arange(0, len(P.pts), step)
    hit = world.touching(P.pts[idx], clearance)
    for a, b in _runs(hit):
        i0, i1 = int(P.seg[idx[a]]), int(P.seg[idx[b]])
        where = f"between points {i0 + 1} and {i1 + 2}" if i1 > i0 else f"between points {i0 + 1} and {i0 + 2}"
        out.append(f"the line passes through or within {clearance:.1f} m of something {where} "
                   f"(about {P.s[idx[a]]:.0f}-{P.s[idx[b]]:.0f} m along)")
    for i, p in enumerate(P.ctrl):
        if p[2] > world.ceiling - 0.3:
            out.append(f"point {i + 1} is above the ceiling ({p[2]:.1f} m; ceiling {world.ceiling:.1f} m)")
        b = world.bounds
        if not (b[0] + 1 <= p[0] <= b[2] - 1 and b[1] + 1 <= p[1] <= b[3] - 1):
            out.append(f"point {i + 1} is outside the flying area")
    if world.touching(P.ctrl[:1], 0.4)[0]:
        out.append("the first point (the take-off) is inside or touching something")
    return out


def _runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))
