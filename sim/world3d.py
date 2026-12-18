"""Everything the real drone can hit or sense (DECISIONS 32).

    trees      round trunks: (N, 4) x, y, radius, height, standing on the ground
    boxes      walls, buildings, rocks, moving hazards: (M, 5) x0, y0, x1, y1, height, standing on the ground
    wires      power lines and tripwires: (W, 7) x0, y0, z0, x1, y1, z1, radius. Thin: the 8x8-zone distance
               sensors mostly miss them, the lidar sees them part of the time (sim/sensors.py)
    frames     boxes that need not stand on the ground: (F, 6) x0, y0, z0, x1, y1, z1. The tubes of gates, windows
               and ladders, and flags (sim/fpv_course.py): things to fly through, under or over
    voxels     the user's 3D models as cubes (tools/import_scene.py): real branches, needles and leaves
    ground     flat (z = 0), or the model's terrain

Rays (sensors) and the drone's crash spheres (sim/body.py) are checked against all of them. Rays skip through
empty air in the cube worlds using a coarse map of the distance to the nearest cube (built once per model, cached).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NONE, GROUND, TREE, BOX, WIRE, SOLID, LEAVES, FRAME = range(8)
KIND_NAMES = ("", "ground", "tree", "box", "wire", "branch", "leaves", "frame")


class VoxelGrid:
    """Cubes from a converted model, memory-mapped so all training worlds share one copy in memory."""

    def __init__(self, folder: Path):
        folder = Path(folder)
        self.folder = folder
        meta = json.loads((folder / "meta.json").read_text())
        self.name = folder.name
        self.meta = meta
        self.shape = tuple(int(v) for v in meta["shape"])
        self.pitch = float(meta["pitch"])
        self.origin = np.asarray(meta["origin"], float)
        self.solid = np.load(folder / "solid.npy", mmap_mode="r")
        self.leaves = np.load(folder / "foliage.npy", mmap_mode="r")
        self.ground = np.load(folder / "ground.npy").astype(np.float32)
        self.gpitch = float(meta["ground_pitch"])
        self.k = 2                                         # coarse cells: 2 x 2 x 2 cubes
        self.coarse = tuple(int(np.ceil(s / self.k)) for s in self.shape)
        self.dist = self._distance_map()                   # metres to the nearest cube (coarse, conservative)
        self.hi = self.origin + np.asarray(self.shape) * self.pitch
        # Which tree (or other object) each column of cubes belongs to (tools/label_objects.py), for the black box:
        # -1 = none within reach. objects.json: each object's footprint centre, radius and top.
        f = folder / "objects.npy"
        self.labels = np.load(f, mmap_mode="r") if f.exists() else None
        self.objects = json.loads((folder / "objects.json").read_text()) if (folder / "objects.json").exists() else None

    def _distance_map(self) -> np.ndarray:
        """uint8, tenths of a metre from each coarse cell to the nearest filled one or the ground, minus the cell's
        own size (so it never overstates the free space). Built once (a few seconds, ~0.8 GB), then read from disk."""
        f = self.folder / "distance_v2.npy"
        if f.exists():
            return np.load(f, mmap_mode="r")
        from scipy import ndimage
        n = int(np.prod(self.shape))
        occ = (np.unpackbits(np.asarray(self.solid))[:n] | np.unpackbits(np.asarray(self.leaves))[:n]).astype(bool)
        occ = occ.reshape(self.shape)
        k, cs = self.k, self.coarse
        pad = [(0, c * k - s) for c, s in zip(cs, self.shape)]
        occ = np.pad(occ, pad).reshape(cs[0], k, cs[1], k, cs[2], k).any(axis=(1, 3, 5))
        cp = k * self.pitch                                # the ground: every coarse cell reaching below it is filled
        xs = self.origin[0] + (np.arange(cs[0]) + 0.5) * cp
        ys = self.origin[1] + (np.arange(cs[1]) + 0.5) * cp
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        gz = self.ground_z(np.column_stack([X.ravel(), Y.ravel()])).reshape(cs[0], cs[1])
        z_lo = self.origin[2] + np.arange(cs[2]) * cp
        occ |= z_lo[None, None, :] < gz[..., None]
        d = ndimage.distance_transform_edt(~occ).astype(np.float32) * cp
        d = np.clip(d - np.sqrt(3) * k * self.pitch, 0.0, 25.5)
        out = np.round(d * 10).astype(np.uint8)
        np.save(f, out)
        return np.load(f, mmap_mode="r")

    def _lin(self, P):
        ijk = np.floor((P - self.origin) / self.pitch).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        lin = (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]
        return np.where(ok, lin, 0), ok

    def kind_at(self, P) -> np.ndarray:
        """SOLID, LEAVES or NONE for each point (K, 3)."""
        lin, ok = self._lin(P)
        byte, bit = lin >> 3, 7 - (lin & 7)
        s = ((np.asarray(self.solid[byte]) >> bit) & 1).astype(bool) & ok
        l = ((np.asarray(self.leaves[byte]) >> bit) & 1).astype(bool) & ok
        return np.where(s, SOLID, np.where(l, LEAVES, NONE))

    def free_dist(self, P) -> np.ndarray:
        """Metres of surely-free air around each point (0 near cubes; large outside the grid)."""
        ijk = np.floor((P - self.origin) / (self.k * self.pitch)).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.coarse), axis=1)
        ijk = np.clip(ijk, 0, np.asarray(self.coarse) - 1)
        d = np.asarray(self.dist[ijk[:, 0], ijk[:, 1], ijk[:, 2]]).astype(float) / 10.0
        return np.where(ok, d, 25.5)

    def ground_z(self, xy) -> np.ndarray:
        xy = np.atleast_2d(xy)
        u = (xy[:, 0] - self.origin[0]) * (1.0 / self.gpitch) - 0.5
        v = (xy[:, 1] - self.origin[1]) * (1.0 / self.gpitch) - 0.5
        np.clip(u, 0, self.ground.shape[0] - 1.001, out=u)
        np.clip(v, 0, self.ground.shape[1] - 1.001, out=v)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        g = self.ground
        return ((1 - fu) * (1 - fv) * g[i, j] + fu * (1 - fv) * g[i + 1, j] + (1 - fu) * fv * g[i, j + 1]
                + fu * fv * g[i + 1, j + 1])


class World3D:
    def __init__(self, *, trees=None, boxes=None, wires=None, frames=None, voxels: VoxelGrid | None = None,
                 ceiling: float, bounds, indoor: bool = False, name: str = "", looks=None):
        self.trees = np.zeros((0, 4)) if trees is None else np.asarray(trees, float).reshape(-1, 4)
        self.boxes = np.zeros((0, 5)) if boxes is None else np.asarray(boxes, float).reshape(-1, 5)
        self.wires = np.zeros((0, 7)) if wires is None else np.asarray(wires, float).reshape(-1, 7)
        self.frames = np.zeros((0, 6)) if frames is None else np.asarray(frames, float).reshape(-1, 6)
        self.voxels = voxels
        self.ceiling = float(ceiling)
        self.bounds = np.asarray(bounds, float)               # x0, y0, x1, y1
        self.indoor = indoor
        self.name = name
        self.looks = None if looks is None else list(looks)    # what each frame is made of: for drawing only

    # ---------- the ground ----------
    def ground_z(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float))
        return self.voxels.ground_z(xy[:, :2]) if self.voxels is not None else np.zeros(len(xy))

    # ---------- crashes ----------
    def hit_spheres(self, S: np.ndarray) -> int:
        """What the spheres (K, 4: x, y, z, r) touch: GROUND, TREE, BOX, WIRE, SOLID, LEAVES or NONE."""
        c, r = S[:, :3], S[:, 3]
        if np.any(c[:, 2] - r < self.ground_z(c)):
            return GROUND
        t = self.trees
        if len(t):
            d = np.hypot(t[None, :, 0] - c[:, None, 0], t[None, :, 1] - c[:, None, 1])
            if np.any((d < t[None, :, 2] + r[:, None]) & (c[:, None, 2] < t[None, :, 3] + r[:, None])):
                return TREE
        b = self.boxes
        if len(b):
            rr = r[:, None]
            if np.any((c[:, None, 0] > b[None, :, 0] - rr) & (c[:, None, 0] < b[None, :, 2] + rr)
                      & (c[:, None, 1] > b[None, :, 1] - rr) & (c[:, None, 1] < b[None, :, 3] + rr)
                      & (c[:, None, 2] < b[None, :, 4] + rr)):
                return BOX
        f = self.frames
        if len(f) and np.any(_box_gap(c, f) < r[:, None]):    # the true distance: frames are thin, and passed close
            return FRAME
        w = self.wires
        if len(w):
            if np.any(_point_segment_dist(c, w[:, :3], w[:, 3:6]) < w[None, :, 6] + r[:, None]):
                return WIRE
        if self.voxels is not None:
            v = self.voxels
            if np.min(v.free_dist(c)) <= 0.0:                 # only look closely when cubes are near
                offs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
                P = (c[:, None, :] + offs[None] * r[:, None, None]).reshape(-1, 3)
                k = v.kind_at(P)
                if np.any(k != NONE):
                    return int(k[k != NONE][0])
        return NONE

    def touching(self, P: np.ndarray, r: float) -> np.ndarray:
        """For many points (K, 3): would a ball of radius r there touch anything? (Used to look ahead along the
        drone's path.)"""
        P = np.atleast_2d(P)
        out = P[:, 2] - r < self.ground_z(P)
        t = self.trees
        if len(t):
            d = np.hypot(t[None, :, 0] - P[:, None, 0], t[None, :, 1] - P[:, None, 1])
            out |= np.any((d < t[None, :, 2] + r) & (P[:, None, 2] < t[None, :, 3] + r), axis=1)
        b = self.boxes
        if len(b):
            out |= np.any((P[:, None, 0] > b[None, :, 0] - r) & (P[:, None, 0] < b[None, :, 2] + r)
                          & (P[:, None, 1] > b[None, :, 1] - r) & (P[:, None, 1] < b[None, :, 3] + r)
                          & (P[:, None, 2] < b[None, :, 4] + r), axis=1)
        f = self.frames
        if len(f):
            out |= np.any(_box_gap(P, f) < r, axis=1)
        w = self.wires
        if len(w):
            out |= np.any(_point_segment_dist(P, w[:, :3], w[:, 3:6]) < w[None, :, 6] + r, axis=1)
        if self.voxels is not None:
            v = self.voxels
            near = (v.free_dist(P) <= r) & ~out
            if near.any():
                offs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * r
                Q = (P[near][:, None, :] + offs[None]).reshape(-1, 3)
                hit = (v.kind_at(Q) != NONE).reshape(-1, len(offs)).any(axis=1)
                out[np.nonzero(near)[0][hit]] = True
        return out

    # ---------- the black box: what is near the body, exactly ----------
    def near_objects(self, pos, S: np.ndarray, radius: float = 3.0, keep: int = 6):
        """Every object (not the ground) within `radius` of the body's surface, nearest first, at most `keep`:
        (kind, id, clearance, closest point (3,), sphere index). Clearance is from the body's surface (its collision
        spheres S, (K, 4)) to the object's surface, in m; below 0 = touching. Ids: trees, boxes and wires by their
        row; cube objects by their label (tools/label_objects.py), -1 if unlabelled."""
        c, r = S[:, :3], S[:, 3]
        pos = np.asarray(pos, float)
        out = []
        reach = radius + 0.5
        t = self.trees
        if len(t):
            cand = np.nonzero(np.hypot(t[:, 0] - pos[0], t[:, 1] - pos[1]) - t[:, 2] < reach)[0]
            if len(cand):
                T = t[cand]
                dx, dy = c[:, None, 0] - T[None, :, 0], c[:, None, 1] - T[None, :, 1]
                rh = np.hypot(dx, dy)
                gv = np.maximum(c[:, None, 2] - T[None, :, 3], 0.0)
                d = np.hypot(np.maximum(rh - T[None, :, 2], 0.0), gv) - r[:, None]
                inside = (rh < T[None, :, 2]) & (gv <= 0)
                d = np.where(inside, rh - T[None, :, 2] - r[:, None], d)
                si = d.argmin(axis=0)
                for j, tj in enumerate(cand):
                    k = si[j]
                    if d[k, j] < radius:
                        u = np.array([dx[k, j], dy[k, j]]) / max(rh[k, j], 1e-9)
                        q = np.array([T[j, 0] + u[0] * T[j, 2], T[j, 1] + u[1] * T[j, 2], np.clip(c[k, 2], 0, T[j, 3])])
                        out.append((TREE, int(tj), float(d[k, j]), q, int(k)))
        b = self.boxes
        if len(b):
            dx = np.maximum(np.maximum(b[:, 0] - pos[0], pos[0] - b[:, 2]), 0)
            dy = np.maximum(np.maximum(b[:, 1] - pos[1], pos[1] - b[:, 3]), 0)
            cand = np.nonzero(np.hypot(dx, dy) < reach)[0]
            if len(cand):
                B = b[cand]
                lo = np.stack([B[:, 0], B[:, 1], np.zeros(len(B))], 1)
                hi = np.stack([B[:, 2], B[:, 3], B[:, 4]], 1)
                out += _near_boxes(BOX, cand, lo, hi, c, r, radius)
        f = self.frames
        if len(f):
            cand = np.nonzero(_box_gap(pos[None], f)[0] < reach)[0]
            if len(cand):
                out += _near_boxes(FRAME, cand, f[cand, :3], f[cand, 3:6], c, r, radius)
        w = self.wires
        if len(w):
            cand = np.nonzero(_point_segment_dist(pos[None], w[:, :3], w[:, 3:6])[0] < reach)[0]
            for wj in cand:
                A, Bp = w[wj, :3], w[wj, 3:6]
                u = Bp - A
                s_ = np.clip((c - A) @ u / max(u @ u, 1e-12), 0.0, 1.0)
                Q = A + s_[:, None] * u
                d = np.linalg.norm(c - Q, axis=1) - w[wj, 6] - r
                k = int(d.argmin())
                if d[k] < radius:
                    out.append((WIRE, int(wj), float(d[k]), Q[k].copy(), k))
        v = self.voxels
        if v is not None and float(v.free_dist(pos[None])[0]) < reach:
            out += self._near_cubes(pos, c, r, radius)
        out.sort(key=lambda o: o[2])
        return out[:keep]

    def _near_cubes(self, pos, c, r, radius):
        v = self.voxels
        h = radius + 0.4
        lo = np.clip(np.floor((pos - h - v.origin) / v.pitch).astype(int), 0, np.asarray(v.shape) - 1)
        hi = np.clip(np.ceil((pos + h - v.origin) / v.pitch).astype(int), 0, np.asarray(v.shape))
        if np.any(hi <= lo):
            return []
        # only the coarse cells that can hold cubes (their distance-to-cubes is 0), then their 2x2x2 fine cubes
        clo, chi = lo // v.k, (hi + v.k - 1) // v.k
        cI, cJ, cK = np.meshgrid(*(np.arange(a, b) for a, b in zip(clo, chi)), indexing="ij")
        cI, cJ, cK = cI.ravel(), cJ.ravel(), cK.ravel()
        full = np.asarray(v.dist[cI, cJ, cK]) == 0
        if not full.any():
            return []
        cI, cJ, cK = cI[full], cJ[full], cK[full]
        o = np.array([[a, b, c] for a in range(v.k) for b in range(v.k) for c in range(v.k)])
        I = (cI[:, None] * v.k + o[None, :, 0]).ravel()
        J = (cJ[:, None] * v.k + o[None, :, 1]).ravel()
        K = (cK[:, None] * v.k + o[None, :, 2]).ravel()
        ok = (I < v.shape[0]) & (J < v.shape[1]) & (K < v.shape[2])
        I, J, K = I[ok], J[ok], K[ok]
        lin = (I * v.shape[1] + J) * v.shape[2] + K
        byte, bit = lin >> 3, (7 - (lin & 7)).astype(np.uint8)
        sol = (np.asarray(v.solid[byte]) >> bit) & 1
        lea = (np.asarray(v.leaves[byte]) >> bit) & 1
        occ = np.nonzero(sol | lea)[0]
        if not len(occ):
            return []
        ctr = v.origin + (np.stack([I[occ], J[occ], K[occ]], 1) + 0.5) * v.pitch
        if len(occ) > 192:                                     # the cubes nearest the body are enough
            keep = np.argpartition(np.linalg.norm(ctr - pos, axis=1), 192)[:192]
            occ, ctr = occ[keep], ctr[keep]
        half = v.pitch / 2
        q = np.clip(c[:, None, :], ctr[None] - half, ctr[None] + half)
        d = np.linalg.norm(c[:, None, :] - q, axis=2) - r[:, None]          # (spheres, cubes)
        lab = (np.asarray(v.labels[I[occ], J[occ]]).astype(int) if v.labels is not None
               else np.full(len(occ), -1))
        kind = np.where(sol[occ] == 1, SOLID, LEAVES)
        out = []
        for L in np.unique(lab):
            m = np.nonzero(lab == L)[0]
            dm = d[:, m]
            k, j = np.unravel_index(int(dm.argmin()), dm.shape)
            if dm[k, j] < radius:
                out.append((int(kind[m[j]]), int(L), float(dm[k, j]), q[k, m[j]].copy(), int(k)))
        return out

    # ---------- rays ----------
    def raycast(self, O, D, max_range: float, *, with_wires=True, rng=None, wire_seen=1.0):
        """Distance along each unit ray (K, 3) from O ((3,) or (K, 3)) to the first thing it meets, and what it
        is. Wires are seen with chance wire_seen (thin: a wide sensor beam barely notices them)."""
        D = np.atleast_2d(np.asarray(D, float))
        K = len(D)
        O = np.broadcast_to(np.asarray(O, float), (K, 3))
        best = np.broadcast_to(np.asarray(max_range, float), (K,)).copy()   # one reach, or one per ray
        kind = np.zeros(K, int)

        def take(t, k):
            m = t < best
            best[m] = t[m]
            kind[m] = k

        o0 = O.mean(axis=0)                                   # the sensors sit within cm of each other
        reach = float(np.max(best)) + float(np.max(np.linalg.norm(O - o0, axis=1)))
        trees, boxes, wires, frames = self.trees, self.boxes, self.wires, self.frames
        if len(trees):
            trees = trees[np.hypot(trees[:, 0] - o0[0], trees[:, 1] - o0[1]) - trees[:, 2] < reach]
        if len(boxes):
            dx = np.maximum(np.maximum(boxes[:, 0] - o0[0], o0[0] - boxes[:, 2]), 0)
            dy = np.maximum(np.maximum(boxes[:, 1] - o0[1], o0[1] - boxes[:, 3]), 0)
            boxes = boxes[np.hypot(dx, dy) < reach]
        if len(frames):
            frames = frames[_box_gap(o0[None], frames)[0] < reach]
        if len(wires):
            wires = wires[_point_segment_dist(o0[None], wires[:, :3], wires[:, 3:6])[0] < reach]

        # flat ground (the voxel worlds have their own terrain, marched below)
        if self.voxels is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(D[:, 2] < -1e-9, -O[:, 2] / D[:, 2], np.inf)
            take(np.where(t >= 0, t, np.inf), GROUND)
        if len(trees):
            take(_ray_cylinders(O, D, trees), TREE)
        if len(boxes):
            take(_ray_boxes(O, D, boxes), BOX)
        if len(frames):
            take(_ray_frames(O, D, frames), FRAME)
        if with_wires and len(wires):
            t = _ray_wires(O, D, wires)
            if rng is not None and np.any(np.asarray(wire_seen) < 1.0):
                t = np.where(rng.random(K) < wire_seen, t, np.inf)
            take(t, WIRE)
        if self.voxels is not None:
            t, k = self._march(O, D, best)
            m = t < best
            best[m] = t[m]
            kind[m] = k[m]
        return best, kind

    def _march(self, O, D, limit):
        """Rays through the cube world and over its terrain: big steps through open air, small near things."""
        v = self.voxels
        K = len(D)
        t = np.zeros(K)
        hit_t = np.full(K, np.inf)
        hit_k = np.zeros(K, int)
        act = np.ones(K, bool)
        fine = v.pitch * 0.5
        bottom = v.origin[2]
        for _ in range(400):
            idx = np.nonzero(act)[0]
            if not len(idx):
                break
            P = O[idx] + D[idx] * t[idx, None]
            d = v.free_dist(P)                                # counts the ground too (see _distance_map)
            near = (d <= 0.0) | (P[:, 2] < bottom)
            if near.any():
                j, Pn = idx[near], P[near]
                k = v.kind_at(Pn)
                k = np.where(Pn[:, 2] <= self.ground_z(Pn), GROUND, k)
                got = k != NONE
                hit_t[j[got]], hit_k[j[got]], act[j[got]] = t[j[got]], k[got], False
            step = np.maximum(d, fine)
            t[idx] += step
            done = t[idx] >= limit[idx]
            act[idx[done]] = False
        return hit_t, hit_k


# ---------- geometry helpers (vectorised over rays x things) ----------
def _point_segment_dist(P, A, B):
    """(K, W) distance from each point to each segment."""
    AB = B - A
    L = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12)
    AP = P[:, None, :] - A[None, :, :]
    s = np.clip(np.einsum("kwj,wj->kw", AP, AB) / L[None, :], 0.0, 1.0)
    Q = A[None] + s[..., None] * AB[None]
    return np.linalg.norm(P[:, None, :] - Q, axis=2)


def _ray_cylinders(O, D, T):
    """First hit of each ray on vertical cylinders standing on z = 0 (x, y, r, h)."""
    ox, oy, oz = O[:, 0:1], O[:, 1:2], O[:, 2:3]
    dx, dy, dz = D[:, 0:1], D[:, 1:2], D[:, 2:3]
    cx, cy, r, h = T[None, :, 0], T[None, :, 1], T[None, :, 2], T[None, :, 3]
    fx, fy = ox - cx, oy - cy
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-b - sq) / (2 * a)
        t1 = np.where(c < 0, 0.0, t1)                       # starting inside a trunk: hit at once
    z = oz + dz * t1
    ok = (disc >= 0) & (a > 1e-12) & (t1 >= 0) & (z >= 0) & (z <= h)
    t = np.where(ok, t1, np.inf)
    return t.min(axis=1)


def _box_gap(P, F):
    """(K, F) distance from each point (K, 3) to each box (x0, y0, z0, x1, y1, z1); 0 inside."""
    e = np.maximum(F[None, :, :3] - P[:, None, :], P[:, None, :] - F[None, :, 3:6])
    return np.linalg.norm(np.maximum(e, 0.0), axis=2)


def _near_boxes(kind, cand, lo, hi, c, r, radius):
    """near_objects for boxes (lo, hi corners): the sphere nearest each, if within radius."""
    q = np.clip(c[:, None, :], lo[None], hi[None])
    d = np.linalg.norm(c[:, None, :] - q, axis=2) - r[:, None]
    inside = np.all((c[:, None, :] > lo[None]) & (c[:, None, :] < hi[None]), axis=2)
    depth = np.minimum(c[:, None, :] - lo[None], hi[None] - c[:, None, :]).min(axis=2)
    d = np.where(inside, -depth - r[:, None], d)
    si = d.argmin(axis=0)
    return [(kind, int(bj), float(d[si[j], j]), q[si[j], j].copy(), int(si[j]))
            for j, bj in enumerate(cand) if d[si[j], j] < radius]


def _ray_aabbs(O, D, lo, hi, live):
    """First hit of each ray on boxes given by their corners (B, 3) lo and hi: the slab method. live (B,): False
    for boxes taken away (a hazard's door, open).

    Only the (ray, box) pairs that can meet are tested: a ray can hit a box only if it passes within the box's
    bounding sphere. With many boxes in reach (the park's 1,318 frames, 432 lidar rays) most pairs miss, and
    testing all of them made one flight step take longer than the 50 ms it simulates: the viewer played the flight
    in slow motion. The pairs kept get the very same arithmetic, so the answers are the same to the last bit
    (tests/test_world3d_rays.py)."""
    K, B = len(D), len(lo)
    if K * B < 4096:
        return _ray_aabbs_all(O, D, lo, hi, live)
    o0 = O.mean(axis=0)
    off = float(np.max(np.linalg.norm(O - o0, axis=1)))      # the origins sit within this of o0
    c = 0.5 * (lo + hi)
    R = 0.5 * np.linalg.norm(hi - lo, axis=1) + off + 1e-4     # bounding sphere, widened (never too small)
    v = c - o0
    vv = np.einsum("bj,bj->b", v, v)
    n = np.linalg.norm(D, axis=1)
    p = (D / np.where(n > 0, n, 1.0)[:, None]) @ v.T          # (K, B): how far along each ray the centre is
    miss2 = np.where(p > 0, vv[None] - p * p, vv[None])         # squared distance from the centre to the ray
    ki, bi = np.nonzero((miss2 <= (R * R)[None]) & live[None])
    out = np.full(K, np.inf)
    if len(ki):
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
        t0 = (lo[bi] - O[ki]) * inv[ki]
        t1 = (hi[bi] - O[ki]) * inv[ki]
        tn = np.minimum(t0, t1).max(axis=1)
        tf = np.maximum(t0, t1).min(axis=1)
        t = np.where(tf >= np.maximum(tn, 0), np.maximum(tn, 0), np.inf)
        np.minimum.at(out, ki, t)
    return out


def _ray_aabbs_all(O, D, lo, hi, live):
    """_ray_aabbs testing every (ray, box) pair: for few pairs, and the reference the culled one is checked
    against."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
    t0 = (lo[None] - O[:, None, :]) * inv[:, None, :]
    t1 = (hi[None] - O[:, None, :]) * inv[:, None, :]
    tn = np.minimum(t0, t1).max(axis=2)
    tf = np.maximum(t0, t1).min(axis=2)
    ok = (tf >= np.maximum(tn, 0)) & live[None]
    t = np.where(ok, np.maximum(tn, 0), np.inf)
    return t.min(axis=1)


def _ray_boxes(O, D, B):
    """First hit of each ray on boxes standing on z = 0 (x0, y0, x1, y1, h)."""
    lo = np.stack([B[:, 0], B[:, 1], np.zeros(len(B))], 1)
    hi = np.stack([B[:, 2], B[:, 3], B[:, 4]], 1)
    return _ray_aabbs(O, D, lo, hi, B[:, 4] > 0)


def _ray_frames(O, D, F):
    """First hit of each ray on frames (x0, y0, z0, x1, y1, z1)."""
    return _ray_aabbs(O, D, F[:, :3], F[:, 3:6], F[:, 5] > F[:, 2])


def _ray_wires(O, D, Wr):
    """First pass of each ray within a wire's radius (closest approach between the ray and each wire segment)."""
    A, Bp, r = Wr[:, :3], Wr[:, 3:6], Wr[:, 6]
    u = Bp - A                                              # (W, 3)
    w0 = O[:, None, :] - A[None]                            # (K, W, 3)
    a = 1.0
    b = np.einsum("kj,wj->kw", D, u)
    c = np.einsum("wj,wj->w", u, u)[None]
    d = np.einsum("kj,kwj->kw", D, w0)
    e = np.einsum("wj,kwj->kw", u, w0)
    den = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-12, (b * e - c * d) / den, 0.0)   # along the ray
        q = np.where(den > 1e-12, (a * e - b * d) / den, e / c)  # along the wire
    q = np.clip(q, 0.0, 1.0)
    s = np.maximum(s, 0.0)
    P = O[:, None, :] + s[..., None] * D[:, None, :]
    Q = A[None] + q[..., None] * u[None]
    gap = np.linalg.norm(P - Q, axis=2)
    t = np.where(gap <= r[None], s, np.inf)
    return t.min(axis=1)


def wires_between(rng, points: np.ndarray, n: int, *, z_range=(0.3, 6.0), radius=(0.002, 0.008),
                  span=(3.0, 25.0)) -> np.ndarray:
    """n wires strung between pairs of anchor points (x, y) 3-25 m apart, each at its own height (low ones are
    tripwires), sagging a little. Returns (n, 7)."""
    out = []
    tries = 0
    while len(out) < n and tries < 50 * n and len(points) >= 2:
        tries += 1
        i, j = rng.choice(len(points), 2, replace=False)
        a, b = points[i], points[j]
        L = float(np.hypot(*(b - a)))
        if not span[0] <= L <= span[1]:
            continue
        z0 = rng.uniform(*z_range)
        z1 = float(np.clip(z0 + rng.normal(0, 0.3), z_range[0], z_range[1]))
        out.append([a[0], a[1], z0, b[0], b[1], z1, rng.uniform(*radius)])
    return np.array(out).reshape(-1, 7)
