"""Assign object IDs and bounding metadata to trees, rocks, and obstacles in a voxel arena.

    python tools/label_objects.py arenas/my_scene

Individual objects in a voxelized scene start as unlabeled cubes. Here: trunks are found as separate blobs of solid
cubes between 0.4 and 3 m above the ground (where trunks stand clear of each other); each gets a number. Then every
column of cubes (branches, needles, leaves, at any height) takes the number of the nearest trunk within reach.
Writes, next to the cubes:
    objects.npy    (nx, ny) int32: the object each column belongs to, -1 none
    objects.json   per object: footprint centre (x, y), trunk radius, ground and top heights (m)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.world3d import VoxelGrid  # noqa: E402


def label(folder: Path, lo_m=0.4, hi_m=3.0, reach_m=4.0):
    v = VoxelGrid(folder)
    nx, ny, nz = v.shape
    p = v.pitch
    xs = v.origin[0] + (np.arange(nx) + 0.5) * p
    ys = v.origin[1] + (np.arange(ny) + 0.5) * p
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    g = v.ground_z(np.column_stack([X.ravel(), Y.ravel()])).reshape(nx, ny)
    n = nx * ny * nz
    trunk = np.zeros((nx, ny), bool)
    occ2 = np.zeros((nx, ny), bool)
    top = np.full((nx, ny), -np.inf, np.float32)
    # one x-slab at a time, to stay light on memory
    per = ny * nz
    for i0 in range(0, nx, 64):
        i1 = min(i0 + 64, nx)
        a, b = i0 * per, i1 * per
        s = np.unpackbits(np.asarray(v.solid[a // 8:(b + 7) // 8]))[a % 8:a % 8 + (b - a)].reshape(i1 - i0, ny, nz)
        l = np.unpackbits(np.asarray(v.leaves[a // 8:(b + 7) // 8]))[a % 8:a % 8 + (b - a)].reshape(i1 - i0, ny, nz)
        z = v.origin[2] + (np.arange(nz) + 0.5) * p
        h = z[None, None, :] - g[i0:i1, :, None]
        trunk[i0:i1] = np.any(s.astype(bool) & (h >= lo_m) & (h <= hi_m), axis=2)
        anyc = (s | l).astype(bool)
        occ2[i0:i1] = anyc.any(axis=2)
        zz = np.where(anyc, z[None, None, :], -np.inf)
        top[i0:i1] = zz.max(axis=2)
    lab, count = ndimage.label(trunk, structure=np.ones((3, 3)))
    dist, (ii, jj) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    full = lab[ii, jj].astype(np.int32) - 1                    # nearest trunk's number (0-based)
    full[(dist * p > reach_m) | ~occ2] = -1
    full[lab > 0] = lab[lab > 0] - 1
    objs = []
    idx = ndimage.find_objects(lab)
    for k in range(count):
        m = lab[idx[k]] == k + 1
        I, J = np.nonzero(m)
        I, J = I + idx[k][0].start, J + idx[k][1].start
        own = full == k
        objs.append({"id": k, "x": round(float(xs[I].mean()), 2), "y": round(float(ys[J].mean()), 2),
                     "r": round(float(np.sqrt(len(I) * p * p / np.pi)), 2),
                     "ground": round(float(g[I, J].mean()), 2),
                     "top": round(float(top[own].max()) if own.any() else float(g[I, J].mean() + hi_m), 2)})
    np.save(folder / "objects.npy", full)
    (folder / "objects.json").write_text(json.dumps(objs))
    big = sum(o["r"] >= 0.15 for o in objs)
    print(f"{folder.name}: {count} objects ({big} with a trunk 0.3 m or thicker); "
          f"{np.mean(full[occ2] >= 0):.0%} of the occupied columns belong to one")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--reach", type=float, default=None, help="m from a trunk a branch may be (default 4 m x scale^0.5)")
    a = ap.parse_args()
    for f in a.folders:
        scale = float(json.loads((Path(f) / "meta.json").read_text()).get("scale", 1.0))
        label(Path(f), reach_m=a.reach or 4.0 * max(scale, 1.0) ** 0.5)
