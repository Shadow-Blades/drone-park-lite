"""The real drone's body (DECISIONS 32): every part where it really is, for crashes, sensors and the viewers.

Body axes: x forward (the nose), y left, z up; origin at the middle of the frame, in the plane of the motors.
Sizes from HARDWARE.md (5-inch frame, 225 mm motor to motor, stiff prop guards, camera version) plus the 360°
lidar on top (30b):

    frame        4 arms out to the motors at (±79.5 mm, ±79.5 mm)
    motors       2207-size, 28 mm across; 5.1-inch propellers just above them; guard rings 155 mm across
    stack        flight controller, motor board, onboard computer, sensor hub: 50 x 50 x 30 mm in the middle
    battery      6S 1300 mAh, 75 x 38 x 38 mm, strapped underneath
    lidar        Mid-360-size, 65 mm round, 60 mm tall, on top
    camera       depth camera, 91 x 28 x 18 mm, at the front, under the arms, looking forward
    GPS          puck on a mast at the back, above the lidar
    sensors      6 distance sensors, one on each face; ultrasound down and forward; the floor tracker underneath

Across: 31.5 cm side to side and front to back, 38 cm corner to corner (the guards stick out on the diagonals),
so it fits through a gap more easily nose-first than turned 45°. About 21 cm tall from the battery to the GPS puck.
"""
from __future__ import annotations

import numpy as np

from .quad import ARM, MOTOR_XY

GUARD_R = 0.077          # m, outer radius of each prop guard
PROP_R = 0.065
PROP_Z = 0.022           # propellers spin this high above the motor plane

# What the viewers draw (body axes, metres).
PARTS = {
    "arms": [[0.0, 0.0, 0.0, float(x), float(y), 0.0] for x, y in MOTOR_XY],
    "arm_width": 0.014,
    "motors": [[float(x), float(y), 0.008] for x, y in MOTOR_XY],
    "motor_r": 0.014,
    "props": [[float(x), float(y), PROP_Z] for x, y in MOTOR_XY],
    "prop_r": PROP_R,
    "spin": [1, -1, 1, -1],                                # clockwise seen from above = 1
    "guards": [[float(x), float(y), 0.014] for x, y in MOTOR_XY],
    "guard_r": GUARD_R,
    "boxes": {                                             # name: centre (x, y, z), size (dx, dy, dz)
        "stack": [[0.0, 0.0, 0.0], [0.05, 0.05, 0.03]],
        "battery": [[0.0, 0.0, -0.042], [0.075, 0.038, 0.038]],
        "camera": [[0.072, 0.0, -0.022], [0.018, 0.091, 0.028]],
    },
    "lidar": [[0.0, 0.0, 0.047], 0.0325, 0.06],            # centre of the bottom, radius, height
    "gps": [[-0.055, 0.0, 0.02], [-0.055, 0.0, 0.14], 0.022],  # mast from, to; puck radius
}

# Where the sensors sit and which way they look (body axes): name -> (position, unit direction).
MOUNTS = {
    "tof_front": ((0.060, 0.0, 0.004), (1, 0, 0)),
    "tof_back": ((-0.060, 0.0, 0.004), (-1, 0, 0)),
    "tof_left": ((0.0, 0.034, 0.004), (0, 1, 0)),
    "tof_right": ((0.0, -0.034, 0.004), (0, -1, 0)),
    "tof_up": ((0.030, 0.0, 0.030), (0, 0, 1)),
    "tof_down": ((0.025, 0.0, -0.062), (0, 0, -1)),
    "sonar_down": ((-0.025, 0.0, -0.062), (0, 0, -1)),
    "sonar_front": ((0.078, 0.0, 0.010), (1, 0, 0)),
    "floor": ((0.0, 0.02, -0.062), (0, 0, -1)),
    "camera": ((0.082, 0.0, -0.022), (1, 0, 0)),
    "lidar": ((0.0, 0.0, 0.077), (0, 0, 1)),
}


def collision_spheres() -> np.ndarray:
    """(K, 4): x, y, z, radius of small spheres that together cover the body: what it can hit things with."""
    s = []
    for x, y in MOTOR_XY:
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):       # the guard ring
            s.append([x + (GUARD_R - 0.011) * np.cos(a), y + (GUARD_R - 0.011) * np.sin(a), 0.014, 0.011])
        for a in np.linspace(0, 2 * np.pi, 4, endpoint=False) + np.pi / 4:   # the spinning disc inside it
            s.append([x + 0.034 * np.cos(a), y + 0.034 * np.sin(a), PROP_Z, 0.022])
        s.append([x, y, 0.008, 0.018])                                # the motor
    for x in (-0.02, 0.02):
        s.append([x, 0.0, -0.042, 0.022])                             # battery
    s.append([0.0, 0.0, 0.0, 0.03])                                   # stack
    s.append([0.0, 0.0, 0.077, 0.0325])                               # lidar
    s.append([-0.055, 0.0, 0.14, 0.022])                              # GPS puck
    s.append([-0.055, 0.0, 0.08, 0.006])                              # its mast
    for y in (-0.03, 0.0, 0.03):
        s.append([0.072, y, -0.022, 0.015])                           # depth camera
    return np.array(s)


MOTOR_NAMES = ("front-left", "front-right", "back-right", "back-left")      # MOTOR_XY order (x forward, y left)


def sphere_parts() -> list[str]:
    """The part each collision sphere belongs to, in collision_spheres() order (for the black box: what touched)."""
    out = []
    for m in MOTOR_NAMES:
        out += [f"{m} prop guard"] * 12 + [f"{m} propeller"] * 4 + [f"{m} motor"]
    return out + ["battery"] * 2 + ["flight stack", "lidar", "GPS puck", "GPS mast"] + ["depth camera"] * 3


SPHERES = collision_spheres()
SPHERE_PARTS = sphere_parts()
PART_NAMES = sorted(set(SPHERE_PARTS))
PART_INDEX = [PART_NAMES.index(n) for n in SPHERE_PARTS]           # sphere -> index into PART_NAMES
REACH = float(np.max(np.linalg.norm(SPHERES[:, :3], axis=1) + SPHERES[:, 3]))   # bounding radius, about 0.2 m


def world_spheres(pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The collision spheres placed in the world: (K, 4) with centres = pos + R @ body centre."""
    c = pos + SPHERES[:, :3] @ R.T
    return np.column_stack([c, SPHERES[:, 3]])


def half_widths() -> dict:
    """How wide the body is, measured: side to side, corner to corner, and top to bottom (m)."""
    side = float(np.max(np.abs(SPHERES[:, 1]) + SPHERES[:, 3]))
    diag_dirs = np.array([1.0, 1.0]) / np.sqrt(2)
    diag = float(np.max(np.abs(SPHERES[:, :2] @ diag_dirs) + SPHERES[:, 3]))
    top, bottom = float(np.max(SPHERES[:, 2] + SPHERES[:, 3])), float(np.min(SPHERES[:, 2] - SPHERES[:, 3]))
    return {"side": side, "diagonal": diag, "top": top, "bottom": bottom}
