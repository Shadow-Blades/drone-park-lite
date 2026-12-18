"""Fly a drawn 3D path cleanly through the park: corner smoothing, obstacle avoidance, and speed planning.

    fit()        the line as drawn, smoothed slightly, and moved only where the drone would touch
                 something: nudged aside, or led round an obstacle the shortest way near the line.
    SpeedPlan    flies at drawn speeds, slowing in turns, near obstacles, at hover points, and at the end.
    FastPlan     flies as fast as the upright flight controller can follow the line cleanly.
    DoodlePilot  tracks the planned position, velocity, and acceleration while estimating wind.
    rehearse()   simulates a flight and adjusts clearances/speeds locally until the flight completes cleanly.
    fly_once()   runs one simulated flight scored with sim/path_score.py.
"""
from __future__ import annotations

import copy
import hashlib
import re
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import body as bd
from .path_score import PathScore
from .paths import Path3D
from .quad import G

STEP = 0.05                              # m between samples of the line
WANT = bd.REACH + 0.11                   # m from the drone's centre to anything: comfortable
LEAST = bd.REACH + 0.045                 # m: the tightest it will fly (its bounding ball + tracking error)
OFF_GROUND = 0.30                        # m, the lowest its centre flies above the ground
TAKE_OFF = 0.35                          # m, where it starts above the ground
CALM_MIN = 0.6                           # the softest its pilot's gains get where a body wobbled (rehearse)
LOOK_RATE = 1.0                          # rad/s: the fastest its nose may have to swing to stay on a thing it circles


class Field:
    """Distance from any point to the nearest thing in the world (trees, boxes, wires, cubes; not the ground), up to
    cap, exact for what lies within reach of the given points."""

    def __init__(self, world, near, reach: float = 6.0, cap: float = 2.0):
        self.w, self.cap = world, cap
        self.tree = None
        v = world.voxels
        if v is not None:
            cells = np.unique(np.floor((np.asarray(near) - v.origin) / 2.0).astype(int), axis=0)     # 2 m blocks
            lo_c, seen = v.origin, []
            r = int(np.ceil(reach / 2.0))
            o = np.arange(-r, r + 1)
            around = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
            blocks = np.unique((cells[:, None, :] + around[None]).reshape(-1, 3), axis=0)
            n = int(round(2.0 / v.pitch))
            g = (np.arange(n) + 0.5) * v.pitch
            local = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            for b in np.array_split(blocks, max(len(blocks) // 400, 1)):
                P = (lo_c + b[:, None, :] * 2.0 + local[None]).reshape(-1, 3)
                seen.append(P[v.kind_at(P) != 0])
            C = np.concatenate(seen) if seen else np.zeros((0, 3))
            self.half = v.pitch / 2.0
            self.tree = cKDTree(C) if len(C) else None
            self.C = C

    def ground_gap(self, P):
        P = np.atleast_2d(P)
        return P[:, 2] - self.w.ground_z(P)

    def dist(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        out = np.full(len(P), self.cap)
        for a in range(0, len(P), 512):
            out[a:a + 512] = self._dist(P[a:a + 512])
        return out

    def _dist(self, P):
        w, d = self.w, np.full(len(P), self.cap)
        lo, hi = P.min(axis=0) - self.cap, P.max(axis=0) + self.cap   # only things within cap of these points count
        if len(w.trees):
            t = w.trees
            r = np.hypot(t[None, :, 0] - P[:, None, 0], t[None, :, 1] - P[:, None, 1]) - t[None, :, 2]
            up = P[:, None, 2] - t[None, :, 3]
            d = np.minimum(d, _corner(r, up).min(axis=1))
        if len(w.boxes):
            b = w.boxes
            dx = np.maximum(b[None, :, 0] - P[:, None, 0], P[:, None, 0] - b[None, :, 2])
            dy = np.maximum(b[None, :, 1] - P[:, None, 1], P[:, None, 1] - b[None, :, 3])
            d = np.minimum(d, _corner(_corner(dx, dy), P[:, None, 2] - b[None, :, 4]).min(axis=1))
        f = getattr(w, "frames", ())
        if len(f):
            f = f[np.all(f[:, :3] < hi, axis=1) & np.all(f[:, 3:6] > lo, axis=1)]
        if len(f):                                             # boxes off the ground: gates, windows, flags
            dx = np.maximum(f[None, :, 0] - P[:, None, 0], P[:, None, 0] - f[None, :, 3])
            dy = np.maximum(f[None, :, 1] - P[:, None, 1], P[:, None, 1] - f[None, :, 4])
            dz = np.maximum(f[None, :, 2] - P[:, None, 2], P[:, None, 2] - f[None, :, 5])
            d = np.minimum(d, _corner(_corner(dx, dy), dz).min(axis=1))
        W = w.wires
        if len(W):
            r = W[:, 6:7]
            W = W[np.all(np.minimum(W[:, :3], W[:, 3:6]) - r < hi, axis=1)
                  & np.all(np.maximum(W[:, :3], W[:, 3:6]) + r > lo, axis=1)]
        if len(W):
            from .world3d import _point_segment_dist
            d = np.minimum(d, (_point_segment_dist(P, W[:, :3], W[:, 3:6]) - W[None, :, 6]).min(axis=1))
        if self.tree is not None:
            far = w.voxels.free_dist(P)                        # surely-free air: look closely only near cubes
            d = np.minimum(d, np.where(far >= 0.8, far, np.inf))
            m = far < 0.8
            if m.any():
                k = min(10, len(self.C))
                _, idx = self.tree.query(P[m], k=k, distance_upper_bound=1.3)
                idx = idx.reshape(-1, k)
                ok = idx < len(self.C)
                e = np.abs(P[m][:, None, :] - self.C[np.where(ok, idx, 0)]) - self.half
                o = np.linalg.norm(np.maximum(e, 0.0), axis=2) + np.minimum(e.max(axis=2), 0.0)
                d[m] = np.minimum(d[m], np.where(ok, o, np.inf).min(axis=1))
        return d

    def grad(self, P, h: float = 0.03) -> np.ndarray:
        g = np.zeros_like(P)
        for k in range(3):
            o = np.zeros(3)
            o[k] = h
            g[:, k] = self.dist(P + o) - self.dist(P - o)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return np.where(n > 1e-9, g / np.maximum(n, 1e-9), 0.0)


def _per_sample(A, n):
    """A per-sample array of a fit (len(F.P) rows) at n samples, nearest: None stays None."""
    if A is None:
        return None
    return A[np.round(np.linspace(0, len(A) - 1, n)).astype(int)]


def _corner(a, b):
    """Signed distance to the corner of two half-spaces given the signed distances to each."""
    return np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0)) + np.minimum(np.maximum(a, b), 0.0)


def resample(P, h: float = STEP):
    P = np.asarray(P, float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-9]
    P, d = P[keep], d[keep]
    if len(P) < 2:
        return P.copy(), d
    s = np.linspace(0.0, d[-1], max(int(np.ceil(d[-1] / h)), 1) + 1)
    return np.stack([np.interp(s, d, P[:, k]) for k in range(3)], 1), s


def smooth(P, sigma_m: float, h: float = STEP):
    if len(P) < 5:
        return P.copy()
    a, b = P[0].copy(), P[-1].copy()                     # reflected through both ends, so the ends stay put
    Q = gaussian_filter1d(np.vstack([2 * a - P[:0:-1], P, 2 * b - P[-2::-1]]), sigma_m / h, axis=0, mode="nearest")
    Q = Q[len(P) - 1:2 * len(P) - 1]
    Q[0], Q[-1] = a, b
    return Q


class Fit:
    """What fit() made of a drawing: P the line to fly (every STEP m), and what it had to change."""

    def __init__(self):
        self.P = self.field = None
        self.notes, self.moved, self.clear, self.drawn = [], None, None, None
        self.ok = True


def _limits(world, P, notes=None, height=None):
    """Inside the area and under the ceiling (the hard safety rules), off the ground; and at most height m above the
    ground, if a restriction says so (sim/restrictions.py: max_height)."""
    Q, b = P.copy(), world.bounds
    Q[:, 0] = np.clip(Q[:, 0], b[0] + 3.6, b[2] - 3.6)
    Q[:, 1] = np.clip(Q[:, 1], b[1] + 3.6, b[3] - 3.6)
    if notes is not None and np.abs(Q[:, :2] - P[:, :2]).max() > 0.05:
        notes.append("part of it was outside the flying area: kept 3.6 m inside the edge")
    top = world.ceiling - 0.8
    if notes is not None and P[:, 2].max() > top + 0.05:
        notes.append(f"part of it was above the ceiling: kept under {top:.1f} m")
    g = world.ground_z(Q)
    if height is not None:
        if notes is not None and (P[:, 2] - g).max() > height + 0.05:
            notes.append(f"part of it was higher than allowed: kept under {height:g} m above the ground")
        top = np.minimum(top, g + height)
    Q[:, 2] = np.maximum(np.minimum(Q[:, 2], top), g + OFF_GROUND)
    return Q


def _push(world, field, P, want=WANT, rounds=60, height=None):
    """Nudge the line away from whatever it passes closer than want, smoothly, and no further than needed."""
    X = P.copy()
    for k in range(rounds):
        d = field.dist(X)
        bad = d < want
        if not bad.any():
            break
        U = np.zeros_like(X)
        U[bad] = field.grad(X[bad]) * (want - d[bad])[:, None]
        m = gaussian_filter1d(bad.astype(float), 2.0)
        U = gaussian_filter1d(U, 2.0, axis=0) / np.maximum(m, 0.35)[:, None]
        X = _limits(world, X + 0.7 * U, height=height)
        if k % 4 == 3:
            X = smooth(X, 0.06)
    return X


def _route(world, field, a, b, line, need, pad, height=None):
    """The shortest free way from a to b that stays near the drawn line (scipy's Dijkstra on a 15 cm grid)."""
    h = 0.15 if pad < 4 else 0.2
    lo = np.minimum(np.minimum(a, b), line.min(axis=0)) - pad
    hi = np.maximum(np.maximum(a, b), line.max(axis=0)) + pad
    lo[2] = max(lo[2], float(world.ground_z(np.array([a, b])).min()) - 0.2)
    hi[2] = min(hi[2], world.ceiling - 0.8)
    n = np.maximum(((hi - lo) / h).astype(int) + 1, 2)
    if np.prod(n) > 2_500_000:
        return None
    G = np.stack(np.meshgrid(*[lo[k] + np.arange(n[k]) * h for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    bb = world.bounds
    off = cKDTree(line[::3]).query(G, distance_upper_bound=pad)[0]           # only near the drawn line
    free = np.isfinite(off)
    free &= (G[:, 0] > bb[0] + 3.5) & (G[:, 0] < bb[2] - 3.5) & (G[:, 1] > bb[1] + 3.5) & (G[:, 1] < bb[3] - 3.5)
    free &= G[:, 2] - world.ground_z(G) >= OFF_GROUND
    if height is not None:
        free &= G[:, 2] - world.ground_z(G) <= height
    gd = np.zeros(len(G))
    gd[free] = field.dist(G[free])
    free &= gd >= need
    if not free.any():
        return None
    ids = np.nonzero(free)[0]
    T = cKDTree(G[ids])
    (da, ia), (db, ib) = T.query(a), T.query(b)
    if da > 0.5 or db > 0.5:
        return None
    cost = 1.0 + 0.8 * np.minimum(off, 9.0) + 0.5 * np.maximum(WANT + 0.1 - gd, 0.0) / 0.1
    num = np.arange(len(G)).reshape(n)
    rows, cols, vals = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                sl = lambda d, m: (slice(max(-d, 0), m - max(d, 0)), slice(max(d, 0), m - max(-d, 0)))
                (ax, bx), (ay, by), (az, bz) = sl(dx, n[0]), sl(dy, n[1]), sl(dz, n[2])
                u, v = num[ax, ay, az].ravel(), num[bx, by, bz].ravel()
                ok = free[u] & free[v]
                u, v = u[ok], v[ok]
                rows.append(u)
                cols.append(v)
                vals.append(h * np.sqrt(dx * dx + dy * dy + dz * dz) * 0.5 * (cost[u] + cost[v]))
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(G), len(G))).tocsr()
    d, pred = dijkstra(A, directed=False, indices=ids[ia], return_predecessors=True)
    if not np.isfinite(d[ids[ib]]):
        return None
    out, k = [], ids[ib]
    while k >= 0 and k != ids[ia]:
        out.append(G[k])
        k = pred[k]
    out.append(G[ids[ia]])
    return np.array(out[::-1])


def _runs(mask, join=0):
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > 1 + join)[0]
    return list(zip(idx[np.r_[0, cut + 1]], idx[np.r_[cut, len(idx) - 1]]))


def fit(world, spec: dict, extra=None, height=None) -> Fit:
    """The drawing, made flyable. extra: {sample index range: more room} asked for by a rehearsal. height: at most
    this high above the ground (a restriction, sim/restrictions.py)."""
    F, t0 = Fit(), time.monotonic()
    F.height = height
    src = Path3D.from_spec(spec, per_seg=8 if len(spec["points"]) > 60 else 20)
    P, _ = resample(src.pts)
    F.drawn = P.copy()
    P = _limits(world, P, F.notes, height)
    P, _ = resample(smooth(P, 0.10))
    g0 = float(world.ground_z(P[:1])[0])
    if spec.get("doodle") or P[0, 2] - g0 < 1.0:                # it takes off from the ground
        P[0, 2] = max(P[0, 2], g0 + TAKE_OFF)
    F.field = field = Field(world, P)
    # 1. straight through something: led round it
    for attempt in range(3):
        X = _push(world, field, P, height=height)
        d = field.dist(X)
        through = d < LEAST
        if not through.any():
            break
        done, out = 0, []
        for a, b in _runs(through, join=int(0.6 / STEP)):
            i = max(a - 4, 0)
            while i > done and d[i] < WANT - 0.02:
                i -= 1
            j = min(b + 4, len(X) - 1)
            while j < len(X) - 1 and d[j] < WANT - 0.02:
                j += 1
            if i < done or j <= i:
                continue
            way = None                                         # close by if it can, else further round
            for pad, need in ((1.2, WANT), (2.5, WANT), (1.2, LEAST + 0.01), (2.5, LEAST + 0.01), (5.0, WANT),
                              (5.0, LEAST + 0.01), (9.0, LEAST + 0.03)):
                if pad > 2.5 and time.monotonic() - t0 > 25.0:   # a drawing right through solid rock: not for ever
                    break
                way = _route(world, field, X[i], X[j], P[i:j + 1], need, pad, height)
                if way is not None:
                    break
            if way is None:
                continue
            out.append(X[done:i + 1])
            out.append(way)
            done = j
        if not out:
            break
        out.append(X[done:])
        P, _ = resample(np.vstack(out))
        P, _ = resample(smooth(P, 0.10))
        P = _limits(world, P, height=height)
    # 2. too close: nudged aside
    X = _push(world, field, P, WANT, height=height)
    X, _ = resample(smooth(X, 0.08))
    if extra:
        for p, more in extra:
            near = np.linalg.norm(X - p, axis=1) < 1.0
            if near.any():
                d = field.dist(X)
                U = field.grad(X) * np.maximum(WANT + more - d, 0.0)[:, None] * near[:, None]
                X = _limits(world, X + gaussian_filter1d(U, 4.0, axis=0), height=height)
    X = _push(world, field, X, WANT, height=height)
    X, _ = resample(X)
    for _ in range(3):                                         # smoothing cuts corners: check the result itself
        d = field.dist(X)
        if d.min() >= LEAST:
            break
        X = _push(world, field, X, LEAST + 0.02, rounds=40, height=height)
        X, _ = resample(X)
    F.P = X
    F.clear = field.dist(X) - bd.REACH
    F.moved = cKDTree(F.drawn).query(X)[0]
    s = np.arange(len(X)) * STEP
    for a, b in _runs(F.moved > 0.15, join=int(1.0 / STEP)):
        F.notes.append(f"{s[a]:.0f}-{s[b]:.0f} m along: moved up to {F.moved[a:b + 1].max():.2f} m aside, or it would hit something")
    for a, b in _runs(F.clear < LEAST - bd.REACH - 0.005, join=int(1.0 / STEP)):
        F.ok = False
        F.notes.append(f"{s[a]:.0f}-{s[b]:.0f} m along: no opening wide enough for the drone near your line "
                       f"(it needs {2 * LEAST * 100:.0f} cm); it stops before it")
    if not F.ok:                                               # never into a place it doesn't fit
        a = _runs(F.clear < LEAST - bd.REACH - 0.005)[0][0]
        keep = max(a - int(0.6 / STEP), 2)
        F.P, F.clear, F.moved = F.P[:keep], F.clear[:keep], F.moved[:keep]
    # hover points, speeds and where its nose looks: from the drawn points, at the nearest place along the line
    F.hover, F.vmax = [], np.full(len(F.P), float(np.median(src.speed)))
    dense_s = np.linspace(0, 1, len(F.P))
    ctrl = np.clip(src.ctrl_s / max(src.length, 1e-9), 0, 1)
    F.vmax = np.interp(dense_s, ctrl, src.speed)
    for i in np.nonzero(src.hover_s > 0)[0]:
        lo, hi = int(max(ctrl[i] - 0.08, 0) * len(F.P)), int(min(ctrl[i] + 0.08, 1) * len(F.P)) + 1
        k = lo + int(np.argmin(np.linalg.norm(F.P[lo:hi] - src.ctrl[i], axis=1))) if hi > lo else 0
        F.hover.append((k, float(src.hover_s[i]), int(i)))
    F.look = None                                             # a point its nose is kept on, from each drawn point on
    pts = spec["points"]
    if any(p.get("look") for p in pts):
        L = np.array([[p["look"]["x"], p["look"]["y"]] if p.get("look") else [np.nan, np.nan] for p in pts], float)
        j = np.clip(np.searchsorted(ctrl, dense_s, side="right") - 1, 0, len(L) - 1)
        F.look = L[j]
    return F


class SpeedPlan:
    """When it should be where along the line: (t, s) tables, from how fast each place can be flown."""

    TOL = 0.06                           # m off where it should be before its pilot's clock slows (tolerance)
    SHORT_SLOW = 0.0                     # its pilot's clock rate lost a step while it is short of push (0: none)
    controller = "classic"               # the motor controller its pilot flies through (sim/controller.py)

    def __init__(self, F: Fit, slow=None, a_side=2.5, a_along=2.0, limits=None):
        self.limits = dict(limits or {})  # what the restrictions allow (sim/prepare.py): max_speed, max_side, ...
        a_side = min(a_side, self.limits.get("max_side", np.inf))
        P, self.s = resample(F.P)
        self.P, h = P, (self.s[1] if len(self.s) > 1 else STEP)
        n = len(P)
        self.T = np.gradient(P, h, axis=0)
        self.T /= np.maximum(np.linalg.norm(self.T, axis=1, keepdims=True), 1e-9)
        self.K = gaussian_filter1d(np.gradient(self.T, h, axis=0), 2.0, axis=0)
        k = np.linalg.norm(self.K, axis=1)
        u = np.linspace(0, 1, n)
        clear = self.clear = np.interp(u, np.linspace(0, 1, len(F.clear)), F.clear)
        vmax = np.interp(u, np.linspace(0, 1, len(F.vmax)), F.vmax)
        v = np.minimum(vmax, np.sqrt(a_side / np.maximum(k, 1e-6)))
        v = np.minimum(v, 0.6 + 9.0 * np.maximum(clear - 0.045, 0.0))               # tight places slowly
        v = np.where(self.T[:, 2] < -0.2, np.minimum(v, 2.0 / np.maximum(-self.T[:, 2], 0.2)), v)   # no diving
        for p, factor, radius in slow or []:
            v = np.where(np.linalg.norm(P - p, axis=1) < radius, v * factor, v)
        self.look = _per_sample(getattr(F, "look", None), n) if self.limits.get("drift", True) else None
        v = np.maximum(self.capped(v), 0.15)
        self.stops = []
        for i, dur, name in F.hover:
            j = int(round(i / max(len(F.P) - 1, 1) * (n - 1)))
            v[j] = 0.02
            self.stops.append((j, dur, name))
        v[0] = v[-1] = 0.02
        for i in range(1, n):
            v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_along * h))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_along * h))
        self.v = v
        self.t = np.r_[0.0, np.cumsum(2 * h / np.maximum(v[1:] + v[:-1], 0.02))]
        self.acc = self.K * (v ** 2)[:, None] + self.T * np.gradient(v ** 2 / 2, h)[:, None]
        self.vel = self.T * v[:, None]
        self.length, self.time = float(self.s[-1]), float(self.t[-1])
        self.stop_t = [(float(self.t[j]), dur, name) for j, dur, name in self.stops]

    def at(self, table, t):
        return np.array([np.interp(t, self.t, table[:, k]) for k in range(3)])

    def capped(self, v):
        """Speeds v (m/s at each sample) within the restrictions' top speed, climb rate and sink rate."""
        lim, up = self.limits, self.T[:, 2]
        v = np.minimum(v, lim.get("max_speed", np.inf))
        if self.look is not None:          # its nose on a thing: no faster round it than its nose can swing
            rate = LOOK_RATE
            r = np.hypot(self.look[:, 0] - self.P[:, 0], self.look[:, 1] - self.P[:, 1])
            v = np.where(np.isnan(r), v, np.minimum(v, rate * np.nan_to_num(r, nan=1e9)))
        if "max_climb" in lim:
            v = np.where(up > 0.05, np.minimum(v, lim["max_climb"] / np.maximum(up, 0.05)), v)
        if "max_sink" in lim:
            v = np.where(up < -0.05, np.minimum(v, lim["max_sink"] / np.maximum(-up, 0.05)), v)
        return v

    def restricted(self, acc, v) -> np.ndarray:
        """Where the planned push (acc, m/s^2 at each sample) is more than the restrictions allow: sideways in turns
        (max_side), or leaning further from level (max_tilt, degrees)."""
        lim, bad = self.limits, np.zeros(len(v), bool)
        if "max_side" in lim:
            side = acc - np.sum(acc * self.T, axis=1)[:, None] * self.T
            bad |= np.hypot(side[:, 0], side[:, 1]) > lim["max_side"]
        if "max_tilt" in lim:
            f = acc + np.array([0.0, 0.0, G])
            c = f[:, 2] / np.maximum(np.linalg.norm(f, axis=1), 1e-9)
            bad |= np.degrees(np.arccos(np.clip(c, -1.0, 1.0))) > lim["max_tilt"]
        return bad

    def look_at(self, t):
        """The point (x, y) its nose is kept on at plan time t, or None: along the line."""
        if self.look is None:
            return None
        q = self.look[min(int(np.searchsorted(self.t, t)), len(self.look) - 1)]
        return None if np.isnan(q[0]) else q

    def tolerance(self, t: float) -> float:
        """How far from where it should be at time t its pilot may fall before its clock slows (m)."""
        return self.TOL

    def clock_steps(self, t: float, dt: float):
        """How much its pilot's clock rate may fall and rise in one step (dt s) at time t."""
        return 0.2, 0.05

    def limit(self, cmd, env):
        """The push its pilot may ask for (cmd: world acceleration, m/s^2, changed in place): at most 12 m/s^2 level,
        -6 to 10 up. And whether it asked for more, or for more than the controller's tilt cap gives (short of push)."""
        h = np.hypot(cmd[0], cmd[1])
        short = h > 12.0 or not -6.0 <= cmd[2] <= 10.0
        if h > 12.0:
            cmd[:2] *= 12.0 / h
        cmd[2] = float(np.clip(cmd[2], -6.0, 10.0))
        return cmd, bool(short or h > (G + cmd[2]) * np.tan(env.fc.max_tilt))

    def flight_s(self):
        return 1.5 + 1.6 * self.time + sum(d for _, d, _ in self.stops) + 10.0

    calm_arr = None                      # its pilot's gains at each sample (soften); None: as they are everywhere
    look = None                          # where its nose is kept, at each sample: (x, y), or nan: along the line
    limits = {}

    def calm_at(self, t: float) -> float:
        """How soft its pilot flies at time t (1: as tuned)."""
        return 1.0 if self.calm_arr is None else float(np.interp(t, self.t, self.calm_arr))

    def soften(self, zones):
        """Softer pilot gains near these places ((point, radius m, factor), ...), at least CALM_MIN: rehearse() asks
        for it where a body wobbled off the line, there and not on the whole line."""
        if zones:
            c = np.ones(len(self.P))
            for p, r, f in zones:
                c = np.where(np.linalg.norm(self.P - np.asarray(p), axis=1) < r, c * f, c)
            self.calm_arr = np.maximum(c, CALM_MIN)


class FastPlan(SpeedPlan):
    """As fast as its pilot's controller can follow the line while staying upright: the "fastest" pace.

    Each place is flown at the highest speed whose planned push stays inside what the controller does
    (sim/controller.py), with room left for the pilot's corrections:
        TILT       the push at most 50 degrees from straight up (the controller's cap is 55)
        A_LEVEL    at most 9 m/s^2 of level acceleration (the pilot's own cap is 12)
        A_UP/DOWN  at most 8 m/s^2 up and 5 down (the pilot's caps are 10 and 6)
        A_ALONG    speeding up and braking at 5 m/s^2 at most
        BASE/SLOPE tight places slowly: at most 0.9 + 13.5 x (clearance - 4.5 cm) m/s
        DIVE       sinking at most 2 m/s
    """

    TILT, A_LEVEL, A_UP, A_DOWN, A_ALONG = 50.0, 9.0, 8.0, 5.0, 5.0
    BASE, SLOPE, DIVE, TOP = 0.9, 13.5, 2.0, 16.0          # m/s; m/s per m of clearance; m/s of sink; m/s
    K_TOL, TOL_MAX = 0.35, 0.25
    A_CLOCK, SHORT_SLOW, K_SMOOTH = 5.0, 0.05, 0.20        # m/s^2; clock rate a step; m

    def __init__(self, F: Fit, slow=None, limits=None):
        self.limits = dict(limits or {})
        P, self.s = resample(F.P)
        self.P, h = P, (self.s[1] if len(self.s) > 1 else STEP)
        n = len(P)
        self.T = np.gradient(P, h, axis=0)
        self.T /= np.maximum(np.linalg.norm(self.T, axis=1, keepdims=True), 1e-9)
        self.K = gaussian_filter1d(np.gradient(self.T, h, axis=0), self.K_SMOOTH / h, axis=0)
        self.look = _per_sample(getattr(F, "look", None), n) if self.limits.get("drift", True) else None
        self.clear = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(F.clear)), F.clear)
        rule = np.minimum(self.TOP, self.BASE + self.SLOPE * np.maximum(self.clear - 0.045, 0.0))     # tight: slowly
        cap = rule.copy()
        cap = np.where(self.T[:, 2] < -0.2, np.minimum(cap, self.DIVE / np.maximum(-self.T[:, 2], 0.2)), cap)
        for p, factor, radius in slow or []:
            cap = np.where(np.linalg.norm(P - p, axis=1) < radius, cap * factor, cap)
        cap = np.maximum(self.capped(cap), 0.15)
        self.stops = []
        for i, dur, name in F.hover:
            self.stops.append((int(round(i / max(len(F.P) - 1, 1) * (n - 1))), dur, name))
        rest = [0, n - 1] + [j for j, _, _ in self.stops]
        c, idx = 2.0 * self.A_ALONG * h, np.arange(n)
        for _ in range(60):                     # slower wherever its push would be more than the controller gives
            w = cap ** 2
            w[rest] = 0.02 ** 2
            w = np.minimum.accumulate(w - c * idx) + c * idx                    # speeding up at A_ALONG at most
            w = np.minimum.accumulate((w + c * idx)[::-1])[::-1] - c * idx      # braking at A_ALONG at most
            v = np.sqrt(np.maximum(w, 0.0))
            acc = self.K * (v ** 2)[:, None] + self.T * np.gradient(v ** 2 / 2, h)[:, None]
            bad = self.too_much(acc, v) | self.restricted(acc, v)
            if not bad.any():
                break
            bad = np.convolve(bad.astype(float), np.ones(9), "same") > 0          # and a little round it
            cap = np.where(bad, np.minimum(cap, v * 0.93), cap)
        self.v, self.acc = v, acc
        self.t = np.r_[0.0, np.cumsum(2 * h / np.maximum(v[1:] + v[:-1], 0.02))]
        self.vel = self.T * v[:, None]
        self.length, self.time = float(self.s[-1]), float(self.t[-1])
        self.stop_t = [(float(self.t[j]), dur, name) for j, dur, name in self.stops]
        self.room = minimum_filter1d(self.clear, 41, mode="nearest")               # within 1 m either side

    def too_much(self, acc, v) -> np.ndarray:
        """Where the planned push (acc: m/s^2 at each sample, flown at speeds v) is more than it may plan."""
        level = np.hypot(acc[:, 0], acc[:, 1])
        return ((level > self.A_LEVEL) | (acc[:, 2] > self.A_UP) | (acc[:, 2] < -self.A_DOWN)
                | (level > np.tan(np.radians(self.TILT)) * (acc[:, 2] + G)))

    def tolerance(self, t: float) -> float:
        i = min(int(np.searchsorted(self.t, t)), len(self.room) - 1)
        return float(np.clip(self.K_TOL * self.room[i], self.TOL, self.TOL_MAX))

    def clock_steps(self, t: float, dt: float):
        d = self.A_CLOCK * dt / max(float(np.interp(t, self.t, self.v)), 0.1)       # the target's speed, A_CLOCK
        return min(0.2, d), min(0.05, d)


PACES = {"fastest": FastPlan, "drawn": SpeedPlan}


class DoodlePilot:
    """Flies a SpeedPlan: waits 1.5 s at the start to feel the wind; when it falls behind, its clock slows until
    it has caught up, so it never cuts a corner. How fast its clock may change, and whether it also slows while
    asking for more push than it may, are the plan's (clock_steps, SHORT_SLOW).

    A safety monitor (sim/monitor.py), if given, watches every step: it may hold its clock back where the room ahead is
    running out, or stop it and hold where it is (done then ends the flight, not in a crash). Where the plan keeps its
    nose on a point (SpeedPlan.look: circling a thing, facing it), it yaws to that point instead of along the line."""

    KP, KD, KI, T_WIND, T_LAG, LEAD, HOLD = 12.0, 6.0, 2.0, 0.25, 0.07, 0.08, 1.5
    K_ATT, K_RATE = 14.0, 26.0           # the motor controller, a little quicker than the demo pilot's (8, 18)

    def __init__(self, plan: SpeedPlan, calm: float = 1.0, monitor=None):
        self.p, self.calm = plan, calm   # calm < 1: softer, for a body that wobbled in rehearsal
        self.monitor = monitor           # sim/monitor.SafetyMonitor, or None
        self.tm, self.rate = 0.0, 1.0
        self.I, self.wind, self.cf, self.v_last = np.zeros(3), np.zeros(3), np.zeros(3), None
        self.hold_until, self.todo = self.HOLD, list(plan.stop_t)
        self.s, self.err, self.finished, self.state = 0.0, 0.0, False, "feeling the wind"
        self.short = False               # this step it asked for more push than it may
        self.tilt_set = False

    @property
    def done(self) -> bool:
        """The flight is over: at the end of the line, or stopped by the safety monitor and held there long enough."""
        return self.finished or (self.monitor is not None and self.monitor.stop_at is not None
                                 and self.monitor.done_now)

    def __call__(self, env) -> np.ndarray:
        s, p, dt, N = env.state, self.p, env.cfg.dt, env._nose()
        if not self.tilt_set:            # a restriction on lean holds the classic controller to it too
            if "max_tilt" in p.limits:
                env.fc.max_tilt = min(env.fc.max_tilt, float(np.radians(p.limits["max_tilt"])))
            self.tilt_set = True
        holding = env.t < self.hold_until
        if self.todo and self.tm >= self.todo[0][0] and not holding:
            t0, dur, name = self.todo.pop(0)
            self.tm, self.hold_until, holding = t0, env.t + dur, True
            self.state = f"hovering for {dur:.0f} s"
        elif not holding:
            self.state = "flying your line"
        if self.tm >= p.time:
            self.finished, self.state = True, "at the end of your line"
        still = holding or self.finished
        mon = self.monitor
        if mon is not None:
            mon.watch(env, self, still)
            mon.done_now = mon.done(env)
            if mon.stop_at is not None:
                self.state, still = f"stopped by the safety monitor ({mon.why}): holding", True
        calm = self.calm * p.calm_at(self.tm)
        want = p.at(p.P, self.tm) if mon is None or mon.stop_at is None else mon.stop_at
        vel = np.zeros(3) if still else p.at(p.vel, self.tm) * self.rate
        acc = np.zeros(3) if still else p.at(p.acc, self.tm + self.LEAD) * self.rate ** 2
        e = want - s.pos
        self.err = float(np.linalg.norm(e))
        self.I = np.clip(self.I + self.KI * e * dt, -4.0, 4.0)
        if self.v_last is not None:                               # what the air does to it, beyond what was asked
            self.wind += (1 - np.exp(-dt / self.T_WIND)) * ((s.vel - self.v_last) / dt - self.cf - self.wind)
            self.wind = np.clip(self.wind, -9.0, 9.0)
        self.v_last = s.vel.copy()
        env.fc.k_att, env.fc.k_rate = self.K_ATT, self.K_RATE
        n = np.linalg.norm(e)
        pull = e if n < 0.5 else e * 0.5 / n
        cmd = acc + calm * (self.KD * (vel - s.vel) + self.KP * calm * pull) + self.I - self.wind
        cmd, short = p.limit(cmd, env)                              # short: it asks for more push than it may
        self.short = short
        self.cf += (1 - np.exp(-dt / self.T_LAG)) * (cmd - self.cf)
        self.s = float(np.interp(self.tm, p.t, p.s))
        if not still:
            goal = np.clip(1.0 - (self.err - p.tolerance(self.tm)) / 0.20, 0.15, 1.0)
            if short and p.SHORT_SLOW:
                goal = min(goal, max(self.rate - p.SHORT_SLOW, 0.15))
            if mon is not None:
                goal = min(goal, mon.cap)
            down, up = p.clock_steps(self.tm, dt)
            self.rate += float(np.clip(goal - self.rate, -down, up))
            self.tm += dt * self.rate
        tan = p.at(p.T, self.tm + 0.25)
        look, swing = p.look_at(self.tm), 0.0
        if look is not None:                  # its nose on a point (drift: circling a thing, facing it), led by how fast
            d = look - s.pos[:2]              # the bearing to it turns as it flies round
            tan = np.array([d[0], d[1], 0.0])
            swing = float((d[1] * s.vel[0] - d[0] * s.vel[1]) / max(d @ d, 0.25))
        cur = np.arctan2(N[1, 0], N[0, 0])
        to = np.arctan2(tan[1], tan[0]) if np.hypot(tan[0], tan[1]) > 0.3 else cur
        yaw = float(np.clip(2.5 * ((to - cur + np.pi) % (2 * np.pi) - np.pi), -1.5, 1.5))
        if swing:
            top = 0.95 * env.cfg.max_yaw_rate
            yaw = float(np.clip(yaw + swing, -top, top))
        return np.concatenate([np.clip(N.T @ cmd / env.cfg.max_acc, -1, 1), [yaw / env.cfg.max_yaw_rate]])


def flown(F: Fit, every: float = 0.15):
    """The line to fly, for the viewer: points about 15 cm apart, and where it had to leave the drawing."""
    k = max(int(round(every / STEP)), 1)
    idx = np.unique(np.r_[np.arange(0, len(F.P), k), len(F.P) - 1])
    return np.round(F.P[idx], 3).tolist(), [int(m > 0.15) for m in F.moved[idx]]


BATTERY_S = 600.0         # minimum time budget (s) allowed for a single path flight


def line_budget(F: Fit) -> float:
    """The longest a flight of this line may last at any pace (s): the slowest of its paces' flight_s, and at least
    600 s. The path score's finish is set from it (sim/path_score.py), the same at every pace, so that on any line a
    finish beats every crash and a faster flight of it still scores more."""
    if getattr(F, "budget", None) is None:
        F.budget = float(max(600.0, *(cls(F).flight_s() for cls in (SpeedPlan, FastPlan))))
    return F.budget


def flight_options(spec, F: Fit, plan: SpeedPlan) -> dict:
    i = min(int(0.6 / STEP), len(plan.P) - 1)
    d = plan.P[i] - plan.P[0]
    far = plan.P[min(int(3.0 / STEP), len(plan.P) - 1)] - plan.P[0]
    d = d if np.hypot(d[0], d[1]) > 0.1 else far
    return {"world": spec["world"], "start": F.P[0].tolist(), "heading": float(np.arctan2(d[1], d[0])),
            "flight_s": float(plan.flight_s()), "controller": plan.controller}


def fly_once(env, spec, F: Fit, plan: SpeedPlan, on_step=None):
    """One whole flight of the line in its own world (env: a plain QuadFlightEnv). What happened, and where, its top
    speed and its score (sim/path_score.py). Leaving the line (more than path_score.LOST off it) ends the flight as a
    crash does: "left the line"."""
    env.reset(seed=int(spec["seed"]), options=flight_options(spec, F, plan))
    pilot, tree = DoodlePilot(plan, getattr(plan, "calm", 1.0)), cKDTree(plan.P)
    score = PathScore(plan.P, line_budget(F))
    off, gap, where = [], [], []
    crash, top = "", 0.0
    while not pilot.finished:
        _, _, term, trunc, info = env.step(pilot(env))
        score.step(env.state.pos, env.cfg.dt, crash=bool(term))
        top = max(top, float(np.linalg.norm(env.state.vel)))
        d, _ = tree.query(env.state.pos)
        off.append(float(d))
        gap.append(float(F.field.dist(env.state.pos)[0]))
        where.append(env.state.pos.copy())
        if on_step:
            on_step(pilot)
        if term or trunc:
            crash = info["crash"] or "out of time"
            break
        if score.lost:
            crash = "left the line"
            break
    off, gap = np.array(off), np.array(gap) - bd.REACH
    return {"ok": not crash, "crash": crash, "pos": where[-1].copy(), "t": env.t, "along": pilot.s, "wind": env.wind.kind,
            "off_mean": float(off.mean()), "off_max": float(off.max()), "gap_min": float(gap.min()),
            "gap_at": where[int(np.argmin(gap))].copy(), "top_speed": top, "score": score.total,
            "score_parts": dict(score.parts), "finished": score.finished}


class Fixes:
    """What a rehearsal changed so the line flies cleanly (rehearse): slower, further out, a softer pilot,
    or stopping short, at these places."""

    def __init__(self):
        self.slow, self.extra, self.calm, self.spots, self.cut = [], [], [], [], None


def make_plan(pace: str, F: Fit, fixes: Fixes | None = None, limits=None) -> SpeedPlan:
    """The plan for flying F at this pace (PACES), with a rehearsal's fixes, within these limits (the restrictions:
    sim/prepare.py)."""
    fx = fixes or Fixes()
    plan = PACES[pace](F, fx.slow, limits=limits)
    plan.soften(fx.calm)
    plan.calm = 1.0
    return plan


def _events(plan, name, t_cut):
    return [(float(x[0]), *[tuple(float(c) for c in y) if isinstance(y, (tuple, list, np.ndarray)) else y
                            for y in x[1:]]) for x in getattr(plan, name) if x[0] < t_cut]


def same_start(a: SpeedPlan, b: SpeedPlan, t_cut: float, s_cut: float) -> bool:
    """Whether a flight of plan a and one of plan b are the same flight, step for step, up to plan time t_cut and
    s_cut m along: the plans agree exactly up to there and a little past it (DoodlePilot looks 0.33 s ahead in its
    plan, FastPlan's room 1 m either side, the path score 2.5 m ahead; rehearse() asks for 1 s and 4 m more)."""
    if type(a) is not type(b) or a.controller != b.controller:
        return False
    j = max(int(np.searchsorted(a.t, t_cut)), int(np.searchsorted(a.s, s_cut))) + 25
    ja, jb = min(j, len(a.t)), min(j, len(b.t))
    if ja != jb or (ja < j and a.time != b.time):
        return False
    for k in ("t", "s", "P", "vel", "acc", "T", "v", "room"):
        x, y = getattr(a, k, None), getattr(b, k, None)
        if (x is None) != (y is None) or (x is not None and not np.array_equal(x[:j], y[:j])):
            return False
    ca = np.ones(ja) if a.calm_arr is None else a.calm_arr[:j]
    cb = np.ones(jb) if b.calm_arr is None else b.calm_arr[:j]
    return np.array_equal(ca, cb) and _events(a, "stop_t", t_cut) == _events(b, "stop_t", t_cut)


def _nearest(F: Fit, spot) -> int:
    return int(np.argmin(np.linalg.norm(F.P - np.asarray(spot), axis=1)))


def _cut(F: Fit, spot, note=True):
    """F stops 1 m before the place along it nearest spot (it can't get past there cleanly)."""
    i = _nearest(F, spot)
    keep = max(i - int(1.0 / STEP), 20)
    if keep >= len(F.P):
        return
    F.P, F.clear, F.moved, F.vmax = F.P[:keep], F.clear[:keep], F.moved[:keep], F.vmax[:keep]
    if getattr(F, "look", None) is not None:
        F.look = F.look[:keep]
    F.hover = [h for h in F.hover if h[0] < keep]
    if note:
        F.notes.append(f"it could not get past {i * STEP:.0f} m along without coming too close: it stops before it")
    F.ok = False


def rehearse(make_env, spec, tries: int = 7, say=lambda m: None, pace: str = "drawn", every_s: float = 10.0,
             trouble=None):
    """Fit, then fly it in private until a whole flight is clean; returns (fit, plan, that flight). pace: "drawn"
    (SpeedPlan) or "fastest" (FastPlan), PACES.

    One flight of the whole line, however long, fixed as it goes. Every every_s s of flying it keeps a snapshot of
    the flight (the world's state, the drone, its pilot). Where it touches anything, comes too close (its ball
    touching: gap 0), strays off the line (path_score.LOST) or runs out of time, it is fixed there:
        slower there (x0.6 within 2.5 m), further out (5 cm more, 4 more each time there), and where it was
        over 18 cm off the line in the 3 s before, its pilot softer within 15 m (x0.85, CALM_MIN at least)
    and flown again from the last snapshot before anything the fix changed (same_start). A mistake 5 km along costs
    seconds, not the 5 km again. After tries - 1 fixes at one place, the line stops just before it (F.ok False, with
    a note). The flight returned is the one a fresh flight of the returned plan flies, step for step, so the live
    flight (the viewer's) is this one again. say: what it is doing, now and then. trouble: for tests, a made-up
    mistake: (env, pilot) -> "" or what went wrong."""
    env = make_env()
    seed = int(spec["seed"])
    env.reset(seed=seed, options={"world": spec["world"]})
    world, fx = env.world, Fixes()
    F = fit(world, spec, fx.extra)
    plan = make_plan(pace, F, fx)
    budget = line_budget(F)
    env.reset(seed=seed, options=flight_options(spec, F, plan))
    pilot, dt = DoodlePilot(plan, plan.calm), env.cfg.dt
    pos, speed, marks = [], [], []
    score, next_mark = PathScore(plan.P, budget), 0.0
    fixes, failure, said, t0 = 0, "", -1, time.monotonic()
    while True:
        failure = ""
        while not pilot.finished:
            if env.t >= next_mark:
                marks.append((len(pos), pilot.tm, pilot.s, plan,
                              copy.deepcopy((env, pilot), {id(env.world): env.world, id(plan): plan})))
                next_mark = env.t + every_s
            _, _, term, trunc, info = env.step(pilot(env))
            p = env.state.pos.copy()
            pos.append(p)
            speed.append(float(np.linalg.norm(env.state.vel)))
            score.step(p, dt, crash=bool(term))
            if term or trunc:
                failure = info["crash"] or "out of time"
            elif score.lost:
                failure = "left the line"
            elif F.field.dist(p)[0] <= bd.REACH:
                failure = "too close"
            elif trouble is not None:
                failure = trouble(env, pilot) or ""
            if failure:
                break
            twentieth = int(20 * pilot.tm / max(plan.time, 1e-9))
            if twentieth > said:
                said = twentieth
                left = (time.monotonic() - t0) * (plan.time - pilot.tm) / max(pilot.tm, 1e-9)
                say(f"{pilot.s / 1000:.1f} of {plan.length / 1000:.1f} km" + (
                    f", about {left / 60:.0f} minutes to go" if left > 90 and pilot.tm > 20 else ""))
        if not failure or fixes >= 200:
            break
        fixes += 1
        spot = pos[-1]
        here = sum(1 for q in fx.spots if np.linalg.norm(q - spot) < 2.0)
        fx.spots.append(spot)
        along = pilot.s
        if here >= tries - 1:
            if fx.cut is None or _nearest(F, spot) < _nearest(F, fx.cut):
                fx.cut = spot
            _cut(F, fx.cut)
            what = "it stops before there"
        else:
            fx.slow.append((spot, 0.6, 2.5))
            fx.extra.append((spot, 0.05 + 0.04 * here))
            recent = np.array(pos[-int(3.0 / dt):])
            if cKDTree(plan.P).query(recent)[0].max() > 0.18:
                fx.calm.append((spot, 15.0, 0.85))
            F = fit(world, spec, fx.extra)
            F.budget = budget                                   # the score's finish stays the line's own
            if fx.cut is not None:
                _cut(F, fx.cut)
            what = "slower and further out there"
        new = make_plan(pace, F, fx)
        while marks and not same_start(marks[-1][3], new, marks[-1][1] + 1.0, marks[-1][2] + 4.0):
            marks.pop()
        if marks:
            n, tm, _, old, snap = marks[-1]
            env, pilot = copy.deepcopy(snap, {id(snap[0].world): snap[0].world, id(old): new})
            pilot.todo = list(new.stop_t)[len(old.stop_t) - len(pilot.todo):]
            env.max_steps = int(round(new.flight_s() / dt))
            del pos[n:], speed[n:]
            marks[-1] = (n, tm, marks[-1][2], new, copy.deepcopy((env, pilot), {id(env.world): env.world, id(new): new}))
        else:
            env.reset(seed=seed, options=flight_options(spec, F, new))
            pilot = DoodlePilot(new, new.calm)
            del pos[:], speed[:]
        plan, next_mark = new, (env.t + every_s if marks else 0.0)
        score = PathScore(plan.P, budget)
        for q in pos:
            score.step(q, dt)
        say(f"{failure} {along:.0f} m along: {what}; on again from {pilot.s:.0f} m")
    P = np.array(pos) if pos else F.P[:1].copy()
    off = cKDTree(plan.P).query(P)[0]
    gap = F.field.dist(P) - bd.REACH
    i = int(np.argmin(gap))
    return F, plan, {"ok": not failure, "crash": failure, "pos": P[-1].copy(), "t": env.t, "along": pilot.s,
                     "wind": env.wind.kind, "off_mean": float(off.mean()), "off_max": float(off.max()),
                     "gap_min": float(gap.min()), "gap_at": P[i].copy(), "top_speed": max(speed, default=0.0),
                     "score": score.total, "score_parts": dict(score.parts), "finished": score.finished,
                     "try": fixes + 1, "fixes": fixes}

_CODE = None


def flight_code() -> str:
    """A fingerprint of the code a flight runs on."""
    global _CODE
    if _CODE is None:
        here, seen, todo = Path(__file__).resolve().parent, set(), ["doodle", "quad_flight", "controller"]
        while todo:
            m = todo.pop()
            f = here / f"{m}.py"
            if m in seen or not f.exists():
                continue
            seen.add(m)
            src = f.read_text()
            todo += re.findall(r"^\s*from \.(\w+) import", src, re.M)
            for names in re.findall(r"^\s*from \. import ([\w, ]+)", src, re.M):
                todo += [n.strip().split(" as ")[0] for n in names.split(",")]
        h = hashlib.sha256()
        for m in sorted(seen):
            h.update(m.encode() + b"\0" + (here / f"{m}.py").read_bytes())
        _CODE = h.hexdigest()
    return _CODE

