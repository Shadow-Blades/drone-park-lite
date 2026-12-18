"""Gymnasium flight simulation environment for the 3D park (classic upright controller)."""
from __future__ import annotations

import importlib
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from . import body as bd
from . import fpv_park
from . import quad as qd
from .air import Wind, near_surface
from .controller import FlightController
from .memory import GroundMemory
from .safety import SoftCeiling, SoftGeofence
from .sensors import LIDAR_AZ, LIDAR_EL, Sensors
from .world3d import KIND_NAMES, NONE

WORLDS = ("fpv_park",)


@dataclass
class FlightConfig:
    flight_s: float = 60.0
    dt: float = 0.05                  # guidance / waypoint step (20 Hz)
    phys_dt: float = 0.002            # rigid-body & motor physics (500 Hz)
    max_acc: float = 25.0             # m/s^2 at normalized command +/-1
    max_yaw_rate: float = 3.0         # rad/s at normalized yaw +/-1
    random_body: bool = True
    cell_m: float = 2.0
    r_new_cell: float = 0.25
    danger_ttc: float = 1.0
    danger_cost: float = 4.0
    r_crash: float = -50.0
    jerk_cost: float = 0.02
    fence_cost: float = 1.0
    geofence_margin: float = 3.0
    r_left: float = -50.0
    memory_rings: tuple = (4.0, 10.0, 20.0, 35.0)
    pos_noise_indoor: float = 0.5
    pos_noise_outdoor: float = 1.5
    pos_drift_s: float = 5.0
    vel_noise: float = 0.15


class QuadFlightEnv(gym.Env):
    metadata = {"render_modes": []}
    LIDAR0, TOF0, CAM0, SONAR0, FLOOR0, IMU0, UP0, VEL0 = 0, 216, 312, 360, 362, 366, 372, 375
    MOTOR0, ACT0, ALT0, MEM0, FREE0, FEEL0, GEO0 = 378, 382, 386, 388, 436, 437, 455
    OBS_DIM = 463

    def __init__(self, config: FlightConfig | None = None, *, worlds=WORLDS):
        self.cfg = config or FlightConfig()
        self.worlds = tuple(worlds)
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (self.OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)

    def _park(self):
        p = importlib.reload(fpv_park).build_park()
        return p.world, p.start.copy(), p.heading, False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c, rng = self.cfg, self.np_random
        opts = options or {}
        kind = opts.get("world") or self.worlds[int(rng.integers(len(self.worlds)))]
        if kind != "fpv_park":
            raise ValueError(f"unsupported world {kind!r}; expected 'fpv_park'")
        self.world, start, heading, dark = self._park()
        self.path_spec = opts.get("path")
        if opts.get("start") is not None:
            start = np.asarray(opts["start"], float).copy()
            heading = float(opts.get("heading", heading))
        self.dark = dark
        self.p = qd.random_params(rng) if c.random_body else qd.QuadParams()
        self.fc = FlightController(qd.QuadParams())
        nominal = qd.QuadParams()
        self.fc.gain = (self.p.mass / nominal.mass) * (nominal.max_thrust / self.p.max_thrust)
        s = self.state = qd.QuadState(pos=start.copy(), quat=qd.quat_from_euler(0.0, 0.0, heading))
        s.rotor = np.sqrt(qd.hover_command(self.p))
        self.motor_cmd = qd.hover_command(self.p)
        self.wind = Wind(rng, indoor=self.world.indoor, bounds=self.world.bounds)
        self.sensors = Sensors(rng, outdoor=not self.world.indoor, dark=dark)
        self.fence = SoftCeiling(self.world.ceiling)
        self.geofence = SoftGeofence(self.world.bounds, c.geofence_margin)
        self.memory = GroundMemory(self.world.bounds, c.cell_m)
        self.memory.visit(start)
        self.memory.new_cells = 0
        self.t, self.steps, self.max_steps = 0.0, 0, int(round(float(opts.get("flight_s", c.flight_s)) / c.dt))
        noise = c.pos_noise_indoor if self.world.indoor else c.pos_noise_outdoor
        self.pos_noise = noise
        self.pos_err = rng.normal(0.0, noise, 3)
        self.last_action = np.zeros(4)
        self.feel = deque([np.zeros(6)] * 3, maxlen=3)
        self.min_ttc, self.fenced_last, self.crash = np.inf, False, ""
        self.start = start.copy()
        self.heading0 = float(heading)
        self.last_parts = {"new_ground": 0.0, "danger": 0.0, "jerk": 0.0, "fence": 0.0, "end": 0.0}
        self.sensors.update(0.0, self.world, s.pos, s.R())
        return self._observe(), self._info(False)

    def _nose(self) -> np.ndarray:
        x = self.state.R()[:, 0]
        h = np.arctan2(x[1], x[0])
        ch, sh = np.cos(h), np.sin(h)
        return np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]])

    def step(self, action):
        c, s, p = self.cfg, self.state, self.p
        a = np.clip(np.asarray(action, float).reshape(4), -1.0, 1.0)
        N = self._nose()
        acc_cmd, yaw_rate = N @ (a[:3] * c.max_acc), float(a[3] * c.max_yaw_rate)
        v_before = s.vel.copy()
        gaps = self.sensors.gaps()
        crash, fenced = NONE, False
        reach = bd.REACH + float(np.linalg.norm(s.vel)) * c.dt * 2 + 0.3
        near = bool(self.world.touching(s.pos[None], reach)[0])
        ground = float(self.world.ground_z(s.pos[None])[0])
        R = s.R()
        for _ in range(int(round(c.dt / c.phys_dt))):
            cmd, hit = self.fence(s.pos, s.vel, acc_cmd)
            cmd, hit2 = self.geofence(s.pos, s.vel, cmd)
            fenced |= hit or hit2
            R = s.R()
            self.motor_cmd = self.fc(cmd, yaw_rate, R, s.rates, s.vel, s.acc, c.phys_dt)
            self.wind.step(c.phys_dt)
            gain, side = near_surface(float(qd.thrusts(s, p).sum()), gaps, R)
            gap = s.pos[2] - ground
            qd.step(s, self.motor_cmd, c.phys_dt, p, wind=self.wind.at(s.pos), ground_gap=gap,
                    thrust_gain=gain, extra_force=side)
            if near and self.world.touching(s.pos[None], bd.REACH)[0]:
                crash = self.world.hit_spheres(bd.world_spheres(s.pos, s.R()))
                if crash != NONE:
                    break
        self.t += c.dt
        self.steps += 1
        self.fenced_last = fenced
        self.sensors.update(self.t, self.world, s.pos, s.R())
        got = (s.vel - v_before) / c.dt
        self.feel.append(np.concatenate([a[:3], np.clip(N.T @ got / c.max_acc, -1.5, 1.5)]))
        ttc = self._time_to_contact(s.pos, s.vel)
        self.min_ttc = min(self.min_ttc, ttc)
        parts = {
            "new_ground": c.r_new_cell * self.memory.visit(s.pos),
            "danger": -c.danger_cost * c.dt * max(0.0, 1.0 - ttc / c.danger_ttc) ** 2,
            "jerk": -c.jerk_cost * float(np.sum((a - self.last_action) ** 2)),
            "fence": -c.fence_cost * c.dt * fenced,
            "end": 0.0,
        }
        self.last_action = a
        b = self.world.bounds
        left = not (b[0] <= s.pos[0] <= b[2] and b[1] <= s.pos[1] <= b[3])
        success = self.steps >= self.max_steps and crash == NONE and not left
        terminated = crash != NONE or left
        truncated = not terminated and success
        if crash != NONE:
            parts["end"] = c.r_crash
            self.crash = KIND_NAMES[crash]
        elif left:
            parts["end"] = c.r_left
            self.crash = "left_area"
        self.last_parts = parts
        return self._observe(), float(sum(parts.values())), terminated, truncated, self._info(success)

    def _time_to_contact(self, pos, vel) -> float:
        speed = float(np.linalg.norm(vel))
        if speed < 0.2:
            return np.inf
        n = int(np.clip(np.ceil(speed * self.cfg.danger_ttc / 0.15), 4, 80))
        ts = np.linspace(self.cfg.danger_ttc / n, self.cfg.danger_ttc, n)
        hit = self.world.touching(pos + ts[:, None] * vel, 0.17)
        return float(ts[np.argmax(hit)]) if hit.any() else np.inf

    def _observe(self) -> np.ndarray:
        c, s, rng = self.cfg, self.state, self.np_random
        R = s.R()
        keep = np.exp(-c.dt / c.pos_drift_s)
        self.pos_err = keep * self.pos_err + np.sqrt(1 - keep * keep) * rng.normal(0.0, self.pos_noise, 3)
        pos_est = s.pos + self.pos_err
        self.memory.remember(pos_est)
        N = self._nose()
        bv = self.sensors.brain_view()
        flow, down, ok = self.sensors.floor(self.world, s.pos, R, s.vel)
        gyro, acc = self.sensors.imu(s, R)
        vel_est = s.vel + rng.normal(0.0, c.vel_noise, 3)
        sonar_down = bv["sonar"][0]
        height = sonar_down if sonar_down < 6.9 else s.pos[2] - float(self.world.ground_z(s.pos[None])[0]) + rng.normal(0, 0.5)
        enc = lambda d, k: 1.0 - np.exp(-np.asarray(d, float) / k)
        obs = np.concatenate([
            enc(bv["lidar"].ravel(), 8.0), np.asarray(bv["tof"]).ravel() / 3.5, enc(bv["camera"].ravel(), 4.0),
            np.asarray(bv["sonar"]) / 7.0,
            np.clip(flow / 10.0, -2, 2), [down / 4.0, float(ok)],
            np.clip(gyro / 5.0, -3, 3), np.clip(acc / 20.0, -3, 3),
            R.T @ np.array([0.0, 0.0, 1.0]),
            np.clip(N.T @ vel_est / 10.0, -4, 4),
            self.sensors.motors(s.rotor),
            self.last_action,
            [np.clip(height / 10.0, -1, 3), np.clip((self.world.ceiling - s.pos[2]) / 10.0, -1, 3)],
            self.memory.view(pos_est, N[:2, 0], c.memory_rings),
            [1.0],
            *self.feel,
            self._fence_view(pos_est, N),
        ])
        return np.clip(obs, -5, 5).astype(np.float32)

    def _fence_view(self, pos_est, N) -> np.ndarray:
        b = self.world.bounds
        a = np.radians(np.arange(8) * 45.0)
        d = (N[:2, :2] @ np.stack([np.cos(a), np.sin(a)])).T
        with np.errstate(divide="ignore"):
            tx = np.where(d[:, 0] > 1e-9, (b[2] - pos_est[0]) / d[:, 0],
                          np.where(d[:, 0] < -1e-9, (b[0] - pos_est[0]) / d[:, 0], np.inf))
            ty = np.where(d[:, 1] > 1e-9, (b[3] - pos_est[1]) / d[:, 1],
                          np.where(d[:, 1] < -1e-9, (b[1] - pos_est[1]) / d[:, 1], np.inf))
        return np.clip(np.minimum(tx, ty) / 30.0, 0.0, 1.0)

    def _info(self, success: bool) -> dict:
        return {"is_success": bool(success), "crash": self.crash, "time_s": self.t, "free_flight": True,
                "new_cells": int(self.memory.new_cells), "min_ttc": float(self.min_ttc), "world": self.world.name,
                "wind": self.wind.kind, "dark": self.dark, "motor_health": list(self.p.health)}

    def snapshot(self, points: int = 400) -> dict:
        s, rd = self.state, self.sensors.read
        pts = rd["lidar_points"]
        if len(pts) > points:
            self._view_rng = getattr(self, "_view_rng", None) or np.random.default_rng(0)
            pts = pts[self._view_rng.choice(len(pts), points, replace=False)]
        return {"t": round(self.t, 2), "pos": np.round(s.pos, 3).tolist(), "vel": np.round(s.vel, 2).tolist(),
                "quat": np.round(s.quat, 4).tolist(), "rotor": np.round(s.rotor, 3).tolist(),
                "motor_cmd": np.round(self.motor_cmd, 3).tolist(), "tilt": round(s.tilt_deg, 1),
                "speed": round(float(np.linalg.norm(s.vel)), 2), "wind": np.round(self.wind.at(s.pos), 2).tolist(),
                "lidar_points": np.round(pts, 2).tolist(), "wire_seen": rd["wire_seen"],
                "tof_min": {k: round(float(v.min()), 2) for k, v in rd["tof"].items()},
                "camera": np.round(rd["camera"], 1).tolist(), "sonar": {k: round(v, 2) for k, v in rd["sonar"].items()},
                "new_m2": int(self.memory.new_cells * self.cfg.cell_m ** 2), "fenced": bool(self.fenced_last),
                "motor_health": list(self.p.health)}

    def world_payload(self) -> dict:
        w = self.world
        return {"name": w.name, "trees": np.round(w.trees, 2).tolist(), "boxes": np.round(w.boxes, 2).tolist(),
                "wires": np.round(w.wires, 3).tolist(), "frames": np.round(w.frames, 3).tolist(), "looks": w.looks,
                "ceiling": round(w.ceiling, 2), "bounds": np.round(w.bounds, 2).tolist(),
                "indoor": w.indoor, "dark": self.dark, "voxels": None, "voxel_meta": None,
                "start": np.round(self.start, 2).tolist(), "parts": bd.PARTS,
                "wind_kind": self.wind.kind, "motor_health": list(self.p.health), "free_flight": True}
