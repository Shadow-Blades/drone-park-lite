"""Turn a 3D model (GLB/glTF) into an arena the sim can fly: a 3D grid of solid cubes, plus a floor plan.

    python -I tools/import_mesh.py path/to/model.glb --out arenas/my_room

Run with -I: the model is a downloaded file, so nothing from its folder or the current folder gets imported.

What it does:
  - glTF is Y-up; the sim is Z-up. Turns the model so z is up, and moves it so the floor is at z = 0.
  - Finds the floor (largest upward-facing level surface) and the ceiling (largest downward-facing one above it).
  - Voxelises every surface at --pitch metres (0.1 m default): sensors, crash checks and the 3D planner will all
    read this grid.
  - Measures the space at flying height: how wide the passages are, how many pillars and wall pieces, whether
    the outside is closed off. Draws a floor plan PNG with the tight passages marked.

Writes <out>.npz (grid, packed bits) and <out>_floorplan.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.morphology import skeletonize

Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])   # (x, y, z) -> (x, -z, y)


def level_surfaces(m: trimesh.Trimesh, up: bool) -> list[tuple[float, float]]:
    """(height, area) of level surfaces facing up (or down), biggest first."""
    n, a, c = m.face_normals, m.area_faces, m.triangles_center
    sel = n[:, 2] > 0.95 if up else n[:, 2] < -0.95
    z = np.round(c[sel, 2], 2)
    vals, inv = np.unique(z, return_inverse=True)
    area = np.bincount(inv, weights=a[sel])
    order = np.argsort(-area)
    return [(float(vals[k]), float(area[k])) for k in order]


def voxelize(triangles: np.ndarray, pitch: float, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mark every cube a triangle passes through, one triangle at a time (memory stays small even for huge
    floor and ceiling planes). A cube counts if the triangle's plane passes within it and the cube centre is
    over the triangle, allowing half a cube of slack at the edges."""
    shape = np.ceil((hi - lo) / pitch).astype(int)
    occ = np.zeros(shape, bool)
    half = pitch / 2
    keep = (triangles[:, :, 2].max(1) >= lo[2]) & (triangles[:, :, 2].min(1) <= hi[2])
    for a, b, c in triangles[keep]:
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-12:
            continue
        n /= L
        t = np.stack([a, b, c])
        i0 = np.clip(np.floor((t.min(0) - half - lo) / pitch).astype(int), 0, shape - 1)
        i1 = np.clip(np.floor((t.max(0) + half - lo) / pitch).astype(int), 0, shape - 1)
        idx = np.stack(np.meshgrid(*[np.arange(i0[k], i1[k] + 1) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        P = lo + (idx + 0.5) * pitch
        d = (P - a) @ n
        near = np.abs(d) <= half * np.abs(n).sum()          # the plane cuts this cube
        idx, P, d = idx[near], P[near], d[near]
        Q = P - np.outer(d, n)                               # cube centre dropped onto the plane
        inside = np.ones(len(Q), bool)
        for p0, p1 in ((a, b), (b, c), (c, a)):
            e = np.cross(n, p1 - p0)
            e /= np.linalg.norm(e)
            inside &= (Q - p0) @ e >= -half * 1.415
        occ[tuple(idx[inside].T)] = True
    return occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True, help="output path without extension, e.g. arenas/backroom")
    ap.add_argument("--pitch", type=float, default=0.1, help="cube size in metres")
    ap.add_argument("--scale", type=float, default=1.0, help="model units -> metres (glTF is metres already)")
    ap.add_argument("--fly-height", type=float, default=1.5, help="height of the floor plan slice (m)")
    args = ap.parse_args()

    scene = trimesh.load(args.model, force="scene")
    m = scene.to_geometry()                       # every mesh with its node transform applied
    m.apply_transform(Y_UP_TO_Z_UP)
    m.apply_scale(args.scale)

    ups = level_surfaces(m, up=True)
    floor_z = ups[0][0]
    downs = [(z, a) for z, a in level_surfaces(m, up=False) if z > floor_z + 1.0]
    ceiling_z = downs[0][0] if downs else None
    m.apply_translation([0, 0, -floor_z])
    ceiling = None if ceiling_z is None else round(ceiling_z - floor_z, 3)

    # Keep what matters for flying: from just below the floor to just above the ceiling.
    top = (ceiling if ceiling else m.bounds[1, 2]) + 0.3
    lo = np.array([m.bounds[0, 0], m.bounds[0, 1], -0.3])
    hi = np.array([m.bounds[1, 0], m.bounds[1, 1], top])
    occ = voxelize(m.triangles, args.pitch, lo, hi)
    corner = lo
    # Hollow pillars, wall insides, under the floor, above the ceiling: closed-off pockets a drone can't reach.
    # Keep only the biggest connected free space; every other pocket becomes solid.
    lab, n = ndimage.label(~occ)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        occ = lab != int(np.argmax(sizes))

    # The space at flying height.
    kz = int(round((args.fly_height - corner[2]) / args.pitch))
    sl = occ[:, :, kz]
    # A wall voxelised as a thin shell can leave pin-holes in a slice; close them so passages are measured right.
    sl = ndimage.binary_closing(sl, iterations=1) | sl
    free = ~sl
    outside = ndimage.binary_propagation(np.zeros_like(free) | _border(free), mask=free)
    inside = free & ~outside
    # If nothing is enclosed, the plan is open to the outside: measure all free space instead.
    region = inside if inside.sum() > 0.2 * free.sum() else free
    clear = ndimage.distance_transform_edt(region) * args.pitch          # metres to the nearest wall
    skel = _prune(skeletonize(region) & (clear > 0), int(round(0.8 / args.pitch)))
    widths = 2 * clear[skel]
    reach = {}
    for width in (0.3, 0.6):     # drone width (m); 15 cm spare each side
        ok = clear > width / 2 + 0.15
        lab2, n2 = ndimage.label(ok)
        biggest = np.bincount(lab2.ravel())[1:].max() if n2 else 0
        # area reachable = the biggest connected patch the drone's centre can use, grown back by its radius
        main = lab2 == (np.argmax(np.bincount(lab2.ravel())[1:]) + 1) if n2 else ok
        grown = ndimage.binary_dilation(main, iterations=int(round((width / 2 + 0.15) / args.pitch))) & region
        reach[f"{int(width * 100)}cm"] = round(float(grown.sum() / region.sum()), 3)
    lab, n_solid = ndimage.label(sl)
    sizes = ndimage.sum(sl, lab, range(1, n_solid + 1)) * args.pitch ** 2
    pillars = int(((sizes > 0.1) & (sizes < 2.0)).sum())

    stats = {
        "source": Path(args.model).name, "pitch": args.pitch, "scale": args.scale,
        "size_m": np.round(np.array(occ.shape) * args.pitch, 2).tolist(),
        "ceiling_m": ceiling, "floor_found_at_model_height": floor_z,
        "enclosed": bool(region is inside), "fly_height": args.fly_height,
        "free_area_m2": round(float(region.sum() * args.pitch ** 2), 1),
        "passage_width_m": {"min": round(float(widths.min()), 2) if len(widths) else None,
                            "p10": round(float(np.percentile(widths, 10)), 2) if len(widths) else None,
                            "median": round(float(np.median(widths)), 2) if len(widths) else None},
        "share_of_passages_under_1_2m": round(float((widths < 1.2).mean()), 3) if len(widths) else None,
        "solid_pieces": int(n_solid), "pillars": pillars,
        "reachable_share_by_drone_width": reach,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), occ_bits=np.packbits(occ.ravel()), shape=np.array(occ.shape),
                        corner=corner, pitch=args.pitch, meta=np.array(json.dumps(stats)))
    _floorplan(sl, region, clear, skel, args.pitch, out.parent / f"{out.name}_floorplan.png")
    print(json.dumps(stats, indent=1))


def _prune(skel: np.ndarray, steps: int) -> np.ndarray:
    """Trim short spurs off a skeleton (they run into corners and look like narrow spots, but aren't passages)."""
    sk = skel.copy()
    k = np.ones((3, 3))
    for _ in range(steps):
        nb = ndimage.convolve(sk.astype(int), k, mode="constant") - sk
        ends = sk & (nb <= 1)
        if not ends.any():
            break
        sk &= ~ends
    return sk


def _border(a: np.ndarray) -> np.ndarray:
    b = np.zeros_like(a, dtype=bool)
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
    return b & a


def _floorplan(solid, region, clear, skel, pitch, path: Path):
    """Walls dark, free space light, passages narrower than 1.2 m red, 1.2-2 m amber. North is up."""
    h, w = solid.shape[1], solid.shape[0]
    img = np.full((h, w, 3), 245, np.uint8)
    img[~region.T[::-1]] = (225, 225, 220)                                    # outside / unreachable
    img[solid.T[::-1]] = (40, 40, 40)
    width = 2 * clear
    tight = ndimage.binary_dilation(skel & (width < 1.2), iterations=2)
    snug = ndimage.binary_dilation(skel & (width >= 1.2) & (width < 2.0), iterations=1)
    img[(snug & region).T[::-1]] = (240, 170, 40)
    img[(tight & region).T[::-1]] = (215, 50, 50)
    scale = max(1, int(round(900 / max(w, h))))
    im = Image.fromarray(img).resize((w * scale, h * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    px = 10 / pitch * scale                                                   # 10 m scale bar
    d.rectangle([10, im.height - 18, 10 + px, im.height - 12], fill=(40, 40, 40))
    d.text((14 + px, im.height - 22), "10 m", fill=(40, 40, 40))
    im.save(path)


if __name__ == "__main__":
    main()
