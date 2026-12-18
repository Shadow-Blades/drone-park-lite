"""End-to-end tests for 3D asset analysis, voxel conversion, and object labeling tools."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

from sim.world3d import LEAVES, SOLID, VoxelGrid


ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"


def _make_mesh(extents, center_y_up, mat_name: str) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center_y_up)
    mesh.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(name=mat_name))
    return mesh


def _build_outdoor_glb(path: Path) -> None:
    scene = trimesh.Scene()
    # glTF uses Y-up; import_scene rotates Y-up -> Z-up
    scene.add_geometry(_make_mesh((16.0, 0.2, 16.0), (0.0, -0.1, 0.0), "ground"), node_name="ground_node")
    scene.add_geometry(_make_mesh((0.6, 3.6, 0.6), (0.0, 1.8, 0.0), "bark_trunk"), node_name="tree_trunk")
    scene.add_geometry(_make_mesh((2.2, 1.4, 2.2), (0.0, 3.8, 0.0), "leaves_canopy"), node_name="tree_leaves")
    scene.add_geometry(_make_mesh((1.6, 1.2, 1.6), (4.0, 0.6, -2.0), "rock_boulder"), node_name="boulder")
    scene.export(path)


def _build_indoor_glb(path: Path) -> None:
    scene = trimesh.Scene()
    # Room: 8m x 8m interior with floor at y=0, ceiling at y=3.5, walls, and a 0.6m interior pillar
    scene.add_geometry(trimesh.creation.box(extents=(10.0, 0.2, 10.0), transform=trimesh.transformations.translation_matrix([0.0, -0.1, 0.0])))
    scene.add_geometry(trimesh.creation.box(extents=(10.0, 0.2, 10.0), transform=trimesh.transformations.translation_matrix([0.0, 3.6, 0.0])))
    for x in (-4.8, 4.8):
        scene.add_geometry(trimesh.creation.box(extents=(0.4, 3.5, 10.0), transform=trimesh.transformations.translation_matrix([x, 1.75, 0.0])))
    for z in (-4.8, 4.8):
        scene.add_geometry(trimesh.creation.box(extents=(10.0, 3.5, 0.4), transform=trimesh.transformations.translation_matrix([0.0, 1.75, z])))
    scene.add_geometry(trimesh.creation.box(extents=(0.6, 3.5, 0.6), transform=trimesh.transformations.translation_matrix([1.5, 1.75, 1.0])))
    scene.export(path)


def test_import_scene_and_label_objects_roundtrip(tmp_path: Path):
    glb = tmp_path / "outdoor_scene.glb"
    arena = tmp_path / "arena_out"
    _build_outdoor_glb(glb)

    info_res = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "import_scene.py"), str(glb), "--info"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "bark_trunk" in info_res.stdout
    assert "leaves_canopy" in info_res.stdout
    assert "rock_boulder" in info_res.stdout
    assert "ground" in info_res.stdout

    conv_res = subprocess.run(
        [
            sys.executable,
            "-I",
            str(TOOLS / "import_scene.py"),
            str(glb),
            "--out",
            str(arena),
            "--pitch",
            "0.25",
            "--ground-pitch",
            "0.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "wrote" in conv_res.stdout
    for fname in ("solid.npy", "foliage.npy", "ground.npy", "meta.json", "preview.png"):
        assert (arena / fname).is_file(), f"missing output file {fname}"

    meta = json.loads((arena / "meta.json").read_text())
    assert meta["pitch"] == 0.25
    assert meta["triangles"]["rock"] > 0
    assert meta["triangles"]["solid"] > 0
    assert meta["triangles"]["foliage"] > 0

    label_res = subprocess.run(
        [sys.executable, str(TOOLS / "label_objects.py"), str(arena)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "objects" in label_res.stdout
    assert (arena / "objects.npy").is_file()
    assert (arena / "objects.json").is_file()

    objs = json.loads((arena / "objects.json").read_text())
    assert len(objs) >= 2  # trunk + boulder
    trunk_obj = max(objs, key=lambda o: o["top"])
    boulder_obj = min(objs, key=lambda o: o["top"])

    # Verify memory-mapped loading through VoxelGrid at detected object centers
    grid = VoxelGrid(arena)
    assert (arena / "distance_v2.npy").is_file()
    assert grid.labels is not None and grid.objects is not None
    trunk_pts = np.array([
        [trunk_obj["x"], trunk_obj["y"], 1.5],
        [boulder_obj["x"], boulder_obj["y"], 0.6],
    ])
    kinds = grid.kind_at(trunk_pts)
    assert kinds[0] == SOLID
    assert kinds[1] == SOLID
    canopy_col = np.column_stack([
        np.full(25, trunk_obj["x"]),
        np.full(25, trunk_obj["y"]),
        np.linspace(3.0, trunk_obj["top"], 25),
    ])
    assert (grid.kind_at(canopy_col) == LEAVES).any()
    assert float(grid.free_dist(np.array([[trunk_obj["x"], trunk_obj["y"], 1.5]]))[0]) < 0.6


def test_import_mesh_creates_voxel_archive_and_floorplan(tmp_path: Path):
    glb = tmp_path / "indoor_room.glb"
    out_base = tmp_path / "room_arena"
    _build_indoor_glb(glb)

    res = subprocess.run(
        [
            sys.executable,
            "-I",
            str(TOOLS / "import_mesh.py"),
            str(glb),
            "--out",
            str(out_base),
            "--pitch",
            "0.2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stats = json.loads(res.stdout)
    assert stats["enclosed"] is True
    assert stats["ceiling_m"] is not None and 3.0 < stats["ceiling_m"] < 4.0
    assert stats["pillars"] >= 1

    npz_file = out_base.with_suffix(".npz")
    png_file = tmp_path / "room_arena_floorplan.png"
    assert npz_file.is_file()
    assert png_file.is_file()

    with np.load(npz_file, allow_pickle=False) as z:
        assert {"occ_bits", "shape", "corner", "pitch", "meta"}.issubset(set(z.files))
        meta = json.loads(str(z["meta"]))
        assert meta["enclosed"] is True
