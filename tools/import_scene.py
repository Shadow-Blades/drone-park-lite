"""Turn a big outdoor 3D model (GLB) into a world the sim can fly, without running out of memory.

    python -I tools/import_scene.py path/to/scene.glb --info
    python -I tools/import_scene.py path/to/scene.glb --out arenas/my_scene

Run with -I: the model is a downloaded file, so nothing from its folder or the current folder gets imported.

Why not trimesh (tools/import_mesh.py does that, for small indoor models): it decodes every texture and copies every
placed tree into one big mesh. The pine forest has 3 tree models placed about 220 times: 2.5 million triangles once
copied out, several GB of memory. This tool reads only the geometry, straight from the file (memory-mapped), one
placed piece at a time, never touches textures, and stops at --max-voxels. Peak memory is about the size of the
output grids (a few hundred MB at most).

What each surface becomes, by its material name, else its mesh name (--as NAME=KIND overrides, NAME may be a
pattern like "*no-bg-preview*"; --info lists them):
    solid    trunks, branches, logs: nothing passes (3D grid)
    rock     rocks, stones, cliffs: solid from the ground up to their top (a scanned rock is only a skin, often with
             no bottom: left as it is, the drone could take off inside it)
    foliage  leaves and needles: blocks the props too, but sensors partly see through it (its own 3D grid)
    ground   terrain and roads: a height map, the floor the drone must stay above
    skip     grass and anything else not worth a crash check

Writes the folder <out>/:
    solid.npy, foliage.npy   packed bits (np.packbits of the (nx, ny, nz) grid, C order). Memory-map them: every
                             environment instance shares one copy instead of loading its own.
    ground.npy               (gx, gy) float16 heights; holes filled from the nearest known ground
    meta.json                grid sizes, pitch, corner, source file, author and licence as the file states them
    preview.png              from above and from the side, to check the import

Frame: z up (glTF is y up), metres (--scale for models built small or large), the middle of the grid at x = y = 0,
the median ground at z = 0.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # (x, y, z) -> (x, -z, y)
KINDS = ("solid", "foliage", "ground", "skip", "rock")
# Checked in this order, first on the material name, then on the mesh name. Names like "Material.004" say nothing.
WORDS = [
    ("foliage", ("leaf", "leaves", "foliage", "needle", "canopy", "crown", "bush", "hedge")),
    ("skip", ("grass", "flower", "sky", "cloud", "decal", "particle")),
    ("ground", ("ground", "terrain", "soil", "dirt", "road", "asphalt", "landscape", "floor", "path", "water",
                "mud", "sand", "plane")),
    ("rock", ("rock", "stone", "boulder", "cliff")),
    ("solid", ("bark", "branch", "trunk", "wood", "log", "cylinder", "pole", "post", "wall", "fence")),
]
SAY_NOTHING = re.compile(r"^(material|mat|default|lambert|phong|standard)[\W_\d]*$", re.I)


# ---------- reading a GLB without loading it ----------
class GLB:
    def __init__(self, path: Path, scale: float = 1.0):
        self.path, self.scale = Path(path), float(scale)
        with open(self.path, "rb") as f:
            magic, _, _ = struct.unpack("<4sII", f.read(12))
            if magic != b"glTF":
                raise SystemExit(f"{path}: not a GLB file")
            jlen, jtype = struct.unpack("<II", f.read(8))
            if jtype != 0x4E4F534A:
                raise SystemExit(f"{path}: the first chunk is not JSON")
            self.g = json.loads(f.read(jlen))
        self.bin0 = 20 + jlen + 8                       # the binary chunk's data starts after its 8-byte header
        need = set(self.g.get("extensionsRequired", []))
        if need:
            raise SystemExit(f"{path}: needs {sorted(need)} (e.g. Draco compression); re-export it uncompressed")
        for b in self.g.get("buffers", []):
            if "uri" in b:
                raise SystemExit(f"{path}: geometry in an outside file ({b['uri']}); use the .glb with it built in")
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def accessor(self, i: int) -> np.ndarray:
        """A view into the file (nothing is copied until it is used)."""
        a = self.g["accessors"][i]
        if "sparse" in a or "bufferView" not in a:
            raise SystemExit("sparse accessors are not supported")
        dt, n = np.dtype(COMP[a["componentType"]]).newbyteorder("<"), NCOMP[a["type"]]
        bv = self.g["bufferViews"][a["bufferView"]]
        off = self.bin0 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * n
        arr = np.ndarray((a["count"], n), dtype=dt, buffer=self.mm, offset=off, strides=(stride, dt.itemsize))
        if a.get("normalized") and dt.kind in "iu":
            arr = np.maximum(arr.astype(np.float32) / np.iinfo(dt).max, -1.0)
        return arr

    def placements(self) -> list[tuple[int, int, np.ndarray]]:
        """(node, mesh, 4x4 matrix into the sim frame) for every placed copy of a mesh."""
        nodes = self.g.get("nodes", [])
        scenes = self.g.get("scenes") or [{"nodes": list(range(len(nodes)))}]
        root = Y_UP_TO_Z_UP @ np.diag([self.scale, self.scale, self.scale, 1.0])
        out, stack = [], [(r, root) for r in scenes[self.g.get("scene", 0)]["nodes"]]
        while stack:
            i, parent = stack.pop()
            n = nodes[i]
            m = parent @ local_matrix(n)
            if "mesh" in n:
                if "EXT_mesh_gpu_instancing" in n.get("extensions", {}):
                    raise SystemExit("GPU instancing (EXT_mesh_gpu_instancing) is not supported yet")
                out.append((i, n["mesh"], m))
            stack += [(c, m) for c in n.get("children", [])]
        return out

    def triangles(self, prim: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """(vertices (V, 3) in the mesh's own frame, triangles (K, 3) vertex indices), or None for points/lines."""
        mode = prim.get("mode", 4)
        pos = self.accessor(prim["attributes"]["POSITION"])
        idx = (self.accessor(prim["indices"])[:, 0].astype(np.int64) if "indices" in prim
               else np.arange(len(pos), dtype=np.int64))
        if mode == 4:
            tri = idx[: len(idx) // 3 * 3].reshape(-1, 3)
        elif mode == 5:
            tri = np.stack([idx[:-2], idx[1:-1], idx[2:]], 1)
        elif mode == 6:
            tri = np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], 1)
        else:
            return None
        return pos, tri


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T          # glTF stores it column by column
    m = np.eye(4)
    m[:3, :3] = quat_matrix(n.get("rotation", [0, 0, 0, 1])) * np.array(n.get("scale", [1, 1, 1]), float)
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def classify(material: str, mesh: str, overrides: dict) -> str:
    for name in (material, mesh):
        for pat, kind in overrides.items():
            if name == pat or fnmatch.fnmatchcase(name, pat):
                return kind
    for name in (material, mesh):
        if not name or SAY_NOTHING.match(name):
            continue
        low = name.lower()
        for kind, words in WORDS:
            if any(w in low for w in words):
                return kind
    return "solid"                                       # unknown: the safe guess is "don't fly through it"


def pieces(glb: GLB, overrides: dict):
    """Every placed primitive: (kind, material name, mesh name, primitive, matrix)."""
    mats, meshes = glb.g.get("materials", []), glb.g.get("meshes", [])
    for _, mi, m in glb.placements():
        mesh = meshes[mi]
        for prim in mesh["primitives"]:
            mat = mats[prim["material"]].get("name", f"material {prim['material']}") if "material" in prim else ""
            yield classify(mat, mesh.get("name", ""), overrides), mat, mesh.get("name", ""), prim, m


# ---------- turning surfaces into points ----------
_UV: dict[int, np.ndarray] = {}


def _bary(n: int) -> np.ndarray:
    if n not in _UV:
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        _UV[n] = np.stack([i[keep], j[keep]], 1).astype(np.float32) / n
    return _UV[n]


def surface_points(T: np.ndarray, step: float, chunk: int = 1_500_000):
    """Points on every triangle of T (K, 3, 3), at most `step` apart, in chunks of about `chunk` points."""
    while len(T):
        e = np.max(np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                             np.linalg.norm(T[:, 0] - T[:, 2], axis=1)]), axis=0)
        n = np.maximum(np.ceil(e / step).astype(np.int64), 1)
        big = n > 48                                    # huge triangles (a ground sheet): split in four first
        for v in np.unique(n[~big]):
            uv = _bary(int(v))
            sel = T[(n == v) & ~big]
            per = max(chunk // len(uv), 1)
            for c in range(0, len(sel), per):
                t = sel[c:c + per]
                a = t[:, 0][:, None]
                yield (a + uv[None, :, :1] * (t[:, 1] - t[:, 0])[:, None]
                       + uv[None, :, 1:] * (t[:, 2] - t[:, 0])[:, None]).reshape(-1, 3)
        B = T[big]
        if not len(B):
            return
        a, b, c = B[:, 0], B[:, 1], B[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.concatenate([np.stack(s, 1) for s in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def placed_triangles(glb: GLB, prim: dict, m: np.ndarray, chunk: int = 200_000):
    got = glb.triangles(prim)
    if got is None:
        return
    pos, tri = got
    P = np.asarray(pos, np.float64) @ m[:3, :3].T + m[:3, 3]
    for c in range(0, len(tri), chunk):
        yield P[tri[c:c + chunk]]


def bounds(glb: GLB, prim: dict, m: np.ndarray) -> np.ndarray:
    """(2, 3) box of a placed primitive, from the min/max the file stores (no geometry read)."""
    a = glb.g["accessors"][prim["attributes"]["POSITION"]]
    lo, hi = np.array(a["min"], float), np.array(a["max"], float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = corners @ m[:3, :3].T + m[:3, 3]
    return np.stack([w.min(0), w.max(0)])


# ---------- the tool ----------
def info(glb: GLB, overrides: dict):
    g = glb.g
    ex = g.get("asset", {}).get("extras", {})
    print(f"{glb.path.name}: {glb.mm.size / 2**20:.0f} MB | {len(g.get('meshes', []))} meshes, "
          f"{len(g.get('nodes', []))} nodes, {len(g.get('materials', []))} materials")
    for k in ("title", "author", "license", "source"):
        if k in ex:
            print(f"  {k}: {ex[k]}")
    rows: dict[str, dict] = {}
    for kind, mat, mesh, prim, m in pieces(glb, overrides):
        r = rows.setdefault(mat or "(none)", {"kind": kind, "tris": 0, "copies": 0, "meshes": set(), "box": None})
        a = g["accessors"][prim["indices"]]["count"] // 3 if "indices" in prim else \
            g["accessors"][prim["attributes"]["POSITION"]]["count"] // 3
        r["tris"] += a
        r["copies"] += 1
        r["meshes"].add(re.sub(r"[._]\d+.*$", "", mesh))
        b = bounds(glb, prim, m)
        r["box"] = b if r["box"] is None else np.stack([np.minimum(r["box"][0], b[0]), np.maximum(r["box"][1], b[1])])
    print(f"  {'material':44s} {'becomes':8s} {'triangles':>10s} {'pieces':>6s}  size x, y, z (m)       meshes")
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["tris"]):
        size = r["box"][1] - r["box"][0]
        print(f"  {name[:44]:44s} {r['kind']:8s} {r['tris']:>10,} {r['copies']:>6}  "
              f"{size[0]:6.1f} {size[1]:6.1f} {size[2]:5.1f}   z {r['box'][0][2]:6.1f}..{r['box'][1][2]:6.1f}  "
              f"{', '.join(sorted(r['meshes'])[:3])}")


def convert(glb: GLB, out: Path, overrides: dict, pitch: float, ground_pitch: float, max_voxels: float,
            margin: float = 1.0, crop_to_ground: bool = False):
    t0 = time.time()
    plist = list(pieces(glb, overrides))
    # 1. Where everything is, from the stored boxes alone.
    box = {k: None for k in KINDS}
    for kind, _, _, prim, m in plist:
        b = bounds(glb, prim, m)
        box[kind] = b if box[kind] is None else np.stack([np.minimum(box[kind][0], b[0]),
                                                          np.maximum(box[kind][1], b[1])])
    things = [box[k] for k in ("solid", "foliage", "rock") if box[k] is not None]
    if not things:
        raise SystemExit("nothing solid or leafy in this model: check the materials with --info")
    lo = np.min([b[0] for b in things], axis=0) - margin
    hi = np.max([b[1] for b in things], axis=0) + margin
    if box["ground"] is not None:
        lo[2] = min(lo[2], box["ground"][0][2] - margin)
        if crop_to_ground:                               # drop whatever stands off the edge of the ground
            lo[:2] = np.maximum(lo[:2], box["ground"][0][:2])
            hi[:2] = np.minimum(hi[:2], box["ground"][1][:2])
    # 2. Grid size within the memory budget.
    while np.prod(np.ceil((hi - lo) / pitch)) > max_voxels:
        pitch = round(pitch + 0.05, 2)
    shape = tuple(int(v) for v in np.ceil((hi - lo) / pitch))
    gshape = tuple(int(v) for v in np.ceil((hi[:2] - lo[:2]) / ground_pitch))
    print(f"grid {shape[0]} x {shape[1]} x {shape[2]} cubes of {pitch} m = {np.prod(shape) / 1e6:.0f} M "
          f"({(hi - lo).round(1).tolist()} m); ground map {gshape[0]} x {gshape[1]} at {ground_pitch} m")
    grids = {"solid": np.zeros(shape, bool), "foliage": np.zeros(shape, bool)}
    ground = np.full(gshape, -np.inf, np.float32)
    counts = {k: 0 for k in KINDS}
    shp = np.array(shape)
    rock_tops = []                                       # per rock piece: (columns i, j, highest cube k)
    # 3. Every placed piece, one at a time.
    for kind, _, _, prim, m in plist:
        if kind == "skip":
            continue
        if kind == "rock":
            top = {}
        for T in placed_triangles(glb, prim, m):
            counts[kind] += len(T)
            step = ground_pitch / 2 if kind == "ground" else pitch / 2
            for p in surface_points(T, step):
                if kind == "ground":
                    ij = np.floor((p[:, :2] - lo[:2]) / ground_pitch).astype(np.int64)
                    ok = np.all((ij >= 0) & (ij < gshape), axis=1)
                    np.maximum.at(ground, (ij[ok, 0], ij[ok, 1]), p[ok, 2].astype(np.float32))
                else:
                    ijk = np.floor((p - lo) / pitch).astype(np.int64)
                    ok = np.all((ijk >= 0) & (ijk < shp), axis=1)
                    ijk = ijk[ok]
                    grids["solid" if kind == "rock" else kind][ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
                    if kind == "rock" and len(ijk):
                        lin = ijk[:, 0] * shp[1] + ijk[:, 1]
                        u, inv = np.unique(lin, return_inverse=True)
                        kmax = np.full(len(u), -1)
                        np.maximum.at(kmax, inv, ijk[:, 2])
                        for a, b in zip(u.tolist(), kmax.tolist()):
                            if b > top.get(a, -1):
                                top[a] = b
        if kind == "rock" and top:
            cols = np.array(list(top.keys()))
            rock_tops.append((cols // shp[1], cols % shp[1], np.array(list(top.values()))))
    print(f"read {sum(counts.values()):,} placed triangles in {time.time() - t0:.0f} s: "
          + ", ".join(f"{k} {v:,}" for k, v in counts.items() if v))
    # 4. Ground: fill holes from the nearest known height; no ground at all = flat at the lowest solid point.
    from scipy import ndimage
    known = np.isfinite(ground)
    if known.any():
        if not known.all():
            _, (ii, jj) = ndimage.distance_transform_edt(~known, return_indices=True)
            ground = ground[ii, jj]
    else:
        ground[:] = lo[2] + margin
    # 5. A model is only the skin of each shape. Rocks: solid from the ground up to their top. Anything else closed
    #    (trunks, logs): any pocket of air that can't reach the open sky round the model. Otherwise the drone could
    #    take off inside a rock.
    gcols = ground_under_cubes(ground, *shape[:2], pitch, ground_pitch)
    filled = 0
    for ii, jj, kk in rock_tops:
        k0 = np.clip(np.floor((gcols[ii, jj] - lo[2]) / pitch).astype(int), 0, shape[2] - 1)
        ks = np.arange(shape[2])
        col = (ks[None, :] >= k0[:, None]) & (ks[None, :] <= kk[:, None])
        filled += int((col & ~grids["solid"][ii, jj, :]).sum())
        grids["solid"][ii, jj, :] |= col
    filled += fill_hollow(grids["solid"], gcols, lo[2], pitch)
    print(f"closed the inside of solid shapes: {filled:,} cubes ({filled * pitch ** 3:.0f} m³)")
    # 6. Centre it: middle of the grid at x = y = 0, median ground at z = 0.
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -float(np.median(ground))])
    origin = lo + shift
    ground = ground + shift[2]
    stats = describe(grids, ground, origin, pitch, ground_pitch)
    out.mkdir(parents=True, exist_ok=True)
    for k, grid in grids.items():
        np.save(out / f"{k}.npy", np.packbits(grid, axis=None))
    np.save(out / "ground.npy", ground.astype(np.float16))
    ex = glb.g.get("asset", {}).get("extras", {})
    meta = {"source": glb.path.name, "scale": glb.scale, "shape": list(shape), "pitch": pitch, "origin": origin.round(3).tolist(),
            "ground_shape": list(gshape), "ground_pitch": ground_pitch, "shift": shift.round(3).tolist(),
            "triangles": counts, "overrides": overrides, "stats": stats, "filled": filled,
            "credit": {k: ex[k] for k in ("title", "author", "license", "source") if k in ex},
            "note": "Made from a downloaded model: check its licence before sharing the model or this grid."}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    preview(grids, ground, origin, pitch, ground_pitch, out / "preview.png")
    print(json.dumps(stats, indent=1))
    print(f"wrote {out}/ ({sum(f.stat().st_size for f in out.iterdir()) / 2**20:.1f} MB) in {time.time() - t0:.0f} s")


def describe(grids, ground, origin, pitch, gp) -> dict:
    """What a drone would meet: trunks at head height, how much of the air is leaves or branches, by height band."""
    from scipy import ndimage
    solid, fol = grids["solid"], grids["foliage"]
    nx, ny, nz = solid.shape
    gz = ground_under_cubes(ground, nx, ny, pitch, gp)          # (nx, ny) ground height under each column
    bands = ((0.5, 2), (2, 5), (5, 10), (10, 20), (20, 40))
    tot, sol, lea = np.zeros(len(bands)), np.zeros(len(bands)), np.zeros(len(bands))
    for k in range(nz):                                         # one height slice at a time: no big temporaries
        h = origin[2] + (k + 0.5) * pitch - gz
        for i, (a, b) in enumerate(bands):
            m = (h >= a) & (h < b)
            tot[i] += m.sum()
            sol[i] += (solid[:, :, k] & m).sum()
            lea[i] += (fol[:, :, k] & m).sum()
    out = {"bands": [{"above_ground_m": f"{a}-{b}", "solid_pct": round(100 * s / t, 2),
                      "foliage_pct": round(100 * f / t, 2)}
                     for (a, b), t, s, f in zip(bands, tot, sol, lea) if t]}
    # trunks: separate solid blobs in a slice 1.5 m above the ground
    k = np.clip(np.round((gz + 1.5 - origin[2]) / pitch - 0.5).astype(int), 0, nz - 1)
    sl = np.take_along_axis(solid, k[..., None], axis=2)[..., 0]
    lab, n = ndimage.label(sl)
    if n:
        areas = ndimage.sum(sl, lab, range(1, n + 1)) * pitch * pitch
        out["trunks_at_1.5m"] = int(n)
        out["trunk_width_median_m"] = round(float(2 * np.sqrt(np.median(areas) / np.pi)), 2)
        free = ndimage.distance_transform_edt(~sl) * pitch
        out["typical_gap_between_trunks_m"] = round(float(2 * np.median(free[~sl])), 1)
    out["ground_height_range_m"] = [round(float(ground.min()), 1), round(float(ground.max()), 1)]
    return out


def fill_hollow(solid: np.ndarray, ground_cols: np.ndarray, z0: float, pitch: float) -> int:
    """Fill (in place) every pocket of air inside the solid cubes that does not connect to the open air at the sides
    or top of the grid. Air under the ground doesn't count as open. Returns the number of cubes filled."""
    from scipy import ndimage
    nz = solid.shape[2]
    zc = z0 + (np.arange(nz) + 0.5) * pitch
    free = ~solid
    for k in range(nz):                                    # slice by slice: no big temporaries
        free[:, :, k] &= zc[k] >= ground_cols
    lab, _ = ndimage.label(free)                           # 6-connected pockets of air
    del free
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                     lab[:, :, -1].ravel()]))
    edge = edge[edge > 0]
    n = 0
    for k in range(nz):
        sl = lab[:, :, k]
        inside = (sl > 0) & ~np.isin(sl, edge)
        n += int(inside.sum())
        solid[:, :, k] |= inside
    return n


def ground_under_cubes(ground, nx, ny, pitch, gp) -> np.ndarray:
    """The ground height under each cube column (both grids start at the same corner)."""
    gi = np.clip((np.arange(nx) + 0.5) * pitch / gp, 0, ground.shape[0] - 1).astype(int)
    gj = np.clip((np.arange(ny) + 0.5) * pitch / gp, 0, ground.shape[1] - 1).astype(int)
    return ground.astype(np.float32)[gi][:, gj]


def preview(grids, ground, origin, pitch, gp, path: Path):
    """From above (ground shading; branches and trunks dark; leaves green) over a side view."""
    from PIL import Image
    solid, fol = grids["solid"], grids["foliage"]
    nx, ny, nz = solid.shape
    gz = ground_under_cubes(ground, nx, ny, pitch, gp)
    dzx, dzy = np.gradient(gz, pitch)
    shade = np.clip(0.55 + 0.35 * (-dzx - dzy) / np.sqrt(2 + dzx ** 2 + dzy ** 2), 0.2, 0.9)
    top = np.stack([shade * 200, shade * 190, shade * 170], -1)
    leaf = np.clip(fol.sum(2) / 8.0, 0, 1)[..., None]
    top = top * (1 - 0.8 * leaf) + np.array([60, 140, 70]) * 0.8 * leaf
    top[solid.any(2)] = (55, 40, 30)
    side = np.full((nz, nx, 3), 245.0)
    sf = fol.any(1).T[::-1]
    side[sf] = (90, 170, 100)
    side[solid.any(1).T[::-1]] = (55, 40, 30)
    gline = np.clip(np.round((gz.min(1) - origin[2]) / pitch).astype(int), 0, nz - 1)
    side[nz - 1 - gline, np.arange(nx)] = (150, 120, 90)
    img = np.concatenate([np.transpose(top, (1, 0, 2))[::-1], np.full((6, nx, 3), 255.0), side]).astype(np.uint8)
    im = Image.fromarray(img)
    if max(im.size) > 1400:
        k = 1400 / max(im.size)
        im = im.resize((int(im.size[0] * k), int(im.size[1] * k)), Image.NEAREST)
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--out", help="output folder, e.g. arenas/pine_forest")
    ap.add_argument("--info", action="store_true", help="list materials and what each becomes, then stop")
    ap.add_argument("--as", dest="overrides", action="append", default=[], metavar="NAME=KIND",
                    help=f"material or mesh name -> one of {KINDS}")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the model's size (it was built small: > 1)")
    ap.add_argument("--pitch", type=float, default=0.2, help="cube size (m) for solid and foliage")
    ap.add_argument("--ground-pitch", type=float, default=0.25)
    ap.add_argument("--crop-to-ground", action="store_true", help="keep only what stands on the ground pieces")
    ap.add_argument("--max-voxels", type=float, default=150e6, help="grid size limit (each grid ~1 byte per cube in "
                    "memory while building); the cube size grows to fit")
    args = ap.parse_args()
    overrides = {}
    for o in args.overrides:
        name, _, kind = o.rpartition("=")
        if kind not in KINDS:
            raise SystemExit(f"--as {o}: kind must be one of {KINDS}")
        overrides[name] = kind
    glb = GLB(Path(args.model), args.scale)
    if args.info or not args.out:
        info(glb, overrides)
        return
    convert(glb, Path(args.out), overrides, args.pitch, args.ground_pitch, args.max_voxels,
            crop_to_ground=args.crop_to_ground)


if __name__ == "__main__":
    sys.exit(main())
