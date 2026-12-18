"""The real drone's senses (DECISIONS 30b, 32): each mounted where sim/body.py puts it, tilting with the body,
with its own rate, reach, noise and failures.

    sensor          where            rate    reach                         weak at
    lidar           on top, 360°     10 Hz   40 m (dark surfaces)          thin wires (sees them about 1 in 3 times)
                    x -7..+52° (Mid-360)
    6 distance      each face        15 Hz   3.5 m indoors or at night,    sunlight; wires (almost never seen)
    sensors (ToF)   (8x8 zones,              1 m outdoors in daylight
                    60° x 60°)
    depth camera    front            30 Hz   0.4-10 m, error grows with    darkness (blind at night), wires
                    73° x 58°                distance squared (10% at 10 m)
    ultrasound      down, front      10 Hz   0.2-7 m, 30° cone              propeller noise (drops out 5% of the time)
    floor tracker   underneath       50 Hz   speed over the ground, <4 m   darkness
    motion (IMU)    in the stack     fast    turn rates and acceleration    slowly drifting bias
    motor speeds    each motor       fast    from the motor board
    GPS             mast             10 Hz   outdoors only, ~1.5 m drift    indoors (no signal)

What the brain gets is built from these readings in sim/quad_flight.py; between updates a sensor holds its last.
"""
from __future__ import annotations

import numpy as np

from .body import MOUNTS
from .world3d import WIRE

LIDAR_AZ, LIDAR_EL = 36, 6                 # bins: 10° around, 6 elevation rings across Livox Mid-360 FOV
LIDAR_EL_MIN, LIDAR_EL_MAX = -7.0, 52.0    # deg (Livox Mid-360 datasheet: -7°..+52°, 59° vertical span)
TOF_ZONES = 4                              # each distance sensor's 8x8 zones, read as 4x4 (one beam per 2x2 block)
CAM_CELLS = (8, 6)                         # depth camera, read as 8 x 6 cells (one beam each)
TOF_NAMES = ("tof_front", "tof_back", "tof_left", "tof_right", "tof_up", "tof_down")


def _basis(d):
    """Two directions square to d: 'up' in the sensor's picture first (body z for sideways-looking sensors,
    body x for up/down-looking ones), then 'left'."""
    d = np.asarray(d, float)
    up = np.array([1.0, 0.0, 0.0]) if abs(d[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    up = up - (up @ d) * d
    up /= np.linalg.norm(up)
    return up, np.cross(up, d) * -1.0


def _grid(d, h_fov, v_fov, nh, nv, sub=1):
    """Unit rays (nv*sub, nh*sub, 3) fanning over a sensor's field of view, in body axes."""
    up, left = _basis(d)
    ah = np.radians(np.linspace(-h_fov / 2, h_fov / 2, nh * sub + 1))
    av = np.radians(np.linspace(-v_fov / 2, v_fov / 2, nv * sub + 1))
    ah, av = (ah[:-1] + ah[1:]) / 2, (av[:-1] + av[1:]) / 2
    H, V = np.meshgrid(ah, av)
    r = (np.asarray(d)[None, None] + np.tan(H)[..., None] * left[None, None] * -1 + np.tan(V)[..., None] * up[None, None])
    return r / np.linalg.norm(r, axis=2, keepdims=True)


def _pool(a, k):
    """Nearest value of each k x k block of a 2D grid."""
    h, w = a.shape
    return a.reshape(h // k, k, w // k, k).min(axis=(1, 3))


class Sensors:
    def __init__(self, rng, *, outdoor: bool, dark: bool):
        self.rng, self.outdoor, self.dark = rng, outdoor, dark
        self.tof_range = 1.0 if (outdoor and not dark) else 3.5
        # lidar: 2 rays across each bin, body axes (Livox Mid-360 -7°..+52° vertical FOV)
        az = np.radians((np.arange(LIDAR_AZ * 2) + 0.5) * (360.0 / (LIDAR_AZ * 2)))
        el = np.radians(LIDAR_EL_MIN + (np.arange(LIDAR_EL) + 0.5) * ((LIDAR_EL_MAX - LIDAR_EL_MIN) / LIDAR_EL))
        A, E = np.meshgrid(az, el)
        self.lidar_dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        self.tof_dirs = {n: _grid(MOUNTS[n][1], 60, 60, TOF_ZONES, TOF_ZONES).reshape(-1, 3) for n in TOF_NAMES}
        self.cam_dirs = _grid(MOUNTS["camera"][1], 73, 58, CAM_CELLS[0], CAM_CELLS[1]).reshape(-1, 3)
        cone = [(0, 0)] + [(15 * np.cos(a), 15 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        self.sonar_dirs = {}
        for n in ("sonar_down", "sonar_front"):
            d = np.asarray(MOUNTS[n][1], float)
            up, left = _basis(d)
            rays = [d + np.tan(np.radians(a)) * up + np.tan(np.radians(b)) * left for a, b in cone]
            self.sonar_dirs[n] = np.array([r / np.linalg.norm(r) for r in rays])
        self.gyro_bias = rng.normal(0, 0.005, 3)
        self.next_t = {"lidar": 0.0, "tof": 0.0, "camera": 0.0, "sonar": 0.0, "gps": 0.0}
        self.gps_err = rng.normal(0, 1.5, 3) * np.array([1, 1, 0.6])
        self.read = {
            "lidar": np.full((LIDAR_EL, LIDAR_AZ), 40.0), "lidar_points": np.zeros((0, 3)),
            "tof": {n: np.full((TOF_ZONES, TOF_ZONES), self.tof_range) for n in TOF_NAMES},
            "camera": np.full((CAM_CELLS[1], CAM_CELLS[0]), 10.0),
            "sonar": {"sonar_down": 7.0, "sonar_front": 7.0},
            "gps": None, "wire_seen": False,
        }

    @staticmethod
    def _origin(pos, R, name):
        return pos + R @ np.asarray(MOUNTS[name][0], float)

    def update(self, t: float, world, pos, R):
        """Take every sensor reading that is due at time t (s)."""
        rng, rd = self.rng, self.read
        if t >= self.next_t["lidar"]:
            self.next_t["lidar"] = t + 0.1
            o = self._origin(pos, R, "lidar")
            D = self.lidar_dirs @ R.T
            d, kind = world.raycast(o, D, 40.0, rng=rng, wire_seen=0.35)
            d = np.where(rng.random(len(d)) < 0.01, 40.0, d + rng.normal(0, 0.02, len(d)))
            d = np.clip(d, 0.1, 40.0)
            g = d.reshape(LIDAR_EL, LIDAR_AZ, 2).min(axis=2)
            rd["lidar"] = g
            hit = d < 39.9
            rd["lidar_points"] = o + D[hit] * d[hit, None]
            rd["wire_seen"] = bool(np.any(kind[hit] == WIRE))
        # The short-range sensors, all in one pass (every brain step): distance sensors, camera, ultrasound, floor.
        O, D, reach, seen, cut = [], [], [], [], {}

        def add(name, dirs, rng_m, wire):
            o = self._origin(pos, R, name.split(":")[0])
            cut[name] = (len(D), len(D) + len(dirs))
            O.append(np.broadcast_to(o, (len(dirs), 3)))
            D.append(dirs @ R.T)
            reach.append(np.full(len(dirs), rng_m))
            seen.append(np.full(len(dirs), wire))
        for n in TOF_NAMES:
            add(n, self.tof_dirs[n], self.tof_range, 0.03)
        if not self.dark:
            add("camera", self.cam_dirs, 10.0, 0.3)
        for n, dirs in self.sonar_dirs.items():
            add(n, dirs, 7.0, 0.0)
        add("floor", np.array([[0.0, 0.0, -1.0]]), 4.0, 0.0)
        Oa, Da = np.vstack(O), np.vstack(D)
        offs = np.cumsum([0] + [len(d) for d in D])
        dist, _ = world.raycast(Oa, Da, np.concatenate(reach), rng=rng, wire_seen=np.concatenate(seen))
        part = {k: dist[offs[i]:offs[i + 1]] for i, k in enumerate(cut)}
        for n in TOF_NAMES:
            d = part[n] * (1 + rng.normal(0, 0.03, len(part[n])))
            rd["tof"][n] = np.clip(d, 0.0, self.tof_range).reshape(TOF_ZONES, TOF_ZONES)
        if self.dark:
            rd["camera"] = np.full((CAM_CELLS[1], CAM_CELLS[0]), 10.0)       # blind: no depth at all
        else:
            d = part["camera"]
            d = d * (1 + rng.normal(0, 0.01, len(d)) * np.maximum(d, 1.0))   # stereo error ~ distance^2
            d = np.where(d < 0.4, 10.0, np.clip(d, 0.4, 10.0))                 # too close: no match
            rd["camera"] = d.reshape(CAM_CELLS[1], CAM_CELLS[0])
        for n in self.sonar_dirs:
            v = float(part[n].min()) * (1 + rng.normal(0, 0.02))
            rd["sonar"][n] = 7.0 if rng.random() < 0.05 else float(np.clip(v, 0.2, 7.0))
        rd["floor_down"] = float(part["floor"][0])
        if self.outdoor and t >= self.next_t["gps"]:
            self.next_t["gps"] = t + 0.1
            keep = np.exp(-0.1 / 10.0)
            self.gps_err = keep * self.gps_err + np.sqrt(1 - keep * keep) * rng.normal(0, 1.5, 3) * np.array([1, 1, .6])
            rd["gps"] = pos + self.gps_err

    def imu(self, s, R):
        """Turn rates (rad/s) and specific force (m/s^2), body axes, as the flight controller's IMU reads them."""
        self.gyro_bias += self.rng.normal(0, 1e-4, 3)
        gyro = s.rates + self.gyro_bias + self.rng.normal(0, 0.02, 3)
        acc = R.T @ (s.acc + np.array([0.0, 0.0, 9.81])) + self.rng.normal(0, 0.15, 3)
        return gyro, acc

    def floor(self, world, pos, R, vel):
        """Floor tracker: speed over the ground (body x, y) and the distance down, within 4 m and with light."""
        down = float(self.read.get("floor_down", 4.0))
        if self.dark or down >= 4.0:
            return np.zeros(2), 4.0, False
        v_b = R.T @ vel
        return v_b[:2] + self.rng.normal(0, 0.05 + 0.02 * down, 2), down, True

    def motors(self, rotor):
        return np.clip(rotor + self.rng.normal(0, 0.02, 4), 0.0, 1.0)

    def gaps(self) -> dict:
        """Nearest surface up, front, back, left, right (m), from the distance sensors (for the downwash)."""
        t = self.read["tof"]
        return {"up": float(t["tof_up"].min()), "front": float(t["tof_front"].min()),
                "back": float(t["tof_back"].min()), "left": float(t["tof_left"].min()),
                "right": float(t["tof_right"].min())}

    def brain_view(self) -> dict:
        """The readings shaped for the brain: lidar bins, distance sensors pooled 4x4, camera cells, ultrasound."""
        rd = self.read
        return {"lidar": rd["lidar"], "tof": np.stack([rd["tof"][n] for n in TOF_NAMES]),
                "camera": rd["camera"], "sonar": np.array([rd["sonar"]["sonar_down"], rd["sonar"]["sonar_front"]])}
