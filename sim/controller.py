"""A classic flight controller for the real drone (DECISIONS 32), like PX4's: "accelerate this way, turn this fast"
in, four motor commands out.

    1. the thrust needed for the wanted acceleration against gravity sets the direction the body's up axis must point
       (tilt capped at max_tilt) and the total thrust
    2. attitude error -> wanted turn rates; turn-rate error -> wanted turning moments (with the body's inertia)
    3. the mixer splits total thrust and moments over the 4 motors, within what each can give

It knows only the standard body (no faults, standard weight). It flies the real physics now, before any brain is
trained, and it is the teacher that body school starts from; the body brain then learns past it (two-prop flight).
"""
from __future__ import annotations

import numpy as np

from .quad import G, MOTOR_XY, RHO, SPIN, QuadParams

MIX = np.vstack([np.ones(4), MOTOR_XY[:, 1], -MOTOR_XY[:, 0], SPIN])   # [thrust, roll, pitch, yaw] = MIX @ T


class FlightController:
    def __init__(self, params: QuadParams | None = None, *, max_tilt_deg: float = 55.0, k_att: float = 8.0,
                 k_rate: float = 18.0):
        p = params or QuadParams()
        self.p, self.max_tilt = p, np.radians(max_tilt_deg)
        self.k_att, self.k_rate = k_att, k_rate
        mix = MIX.copy()
        mix[3] *= p.torque_ratio
        self.unmix = np.linalg.inv(mix)
        self.gain = 1.0                    # learned in flight: how much more thrust than expected this body needs
        self.last_f = None

    def __call__(self, acc_world, yaw_rate: float, R: np.ndarray, rates: np.ndarray, vel=None, acc_meas=None,
                 dt: float = 0.002) -> np.ndarray:
        """Motor commands (0..1 of full thrust) for the wanted world acceleration (gravity not included) and yaw
        rate (rad/s), from the attitude R (body -> world), the body turn rates and, if known, the velocity (used to
        push against the expected air drag, so the acceleration asked for is the one it gets)."""
        p = self.p
        if acc_meas is not None and self.last_f is not None:
            # Hover-thrust learning, like PX4's: if it climbs less than asked, this body needs more thrust.
            err = self.last_f[2] / p.mass - G - float(acc_meas[2])
            self.gain = float(np.clip(self.gain + 6.0 * err / G * dt, 0.6, 1.8))
        f = p.mass * (np.asarray(acc_world, float) + np.array([0.0, 0.0, G]))
        if vel is not None:
            air = R.T @ np.asarray(vel, float)
            drag = -0.5 * RHO * np.asarray(p.drag_area) * np.abs(air) * air - p.rotor_drag * np.array([air[0], air[1], 0])
            f = f - R @ drag
        if f[2] < 0.2 * p.mass * G:                              # never ask to point the props downwards
            f[2] = 0.2 * p.mass * G
        h = np.hypot(f[0], f[1])
        lim = f[2] * np.tan(self.max_tilt)
        if h > lim:
            f[:2] *= lim / h
        z_d = f / np.linalg.norm(f)
        self.last_f = f.copy()
        total = float(f @ R[:, 2]) * self.gain                   # thrust along where the body points now
        # Wanted attitude: up axis z_d, keeping today's heading.
        x_c = R[:, 0] - (R[:, 0] @ z_d) * z_d
        if np.linalg.norm(x_c) < 1e-6:
            x_c = np.cross(R[:, 1], z_d)
        x_d = x_c / np.linalg.norm(x_c)
        R_d = np.column_stack([x_d, np.cross(z_d, x_d), z_d])
        E = 0.5 * (R_d.T @ R - R.T @ R_d)
        e = np.array([E[2, 1], E[0, 2], E[1, 0]])                # attitude error (body axes)
        w_d = -self.k_att * e
        w_d[2] += yaw_rate
        I = np.asarray(p.inertia)
        tq = I * (-self.k_rate * (rates - w_d)) + np.cross(rates, I * rates)
        T = self.unmix @ np.array([max(total, 0.0), *tq])
        if T.min() < 0 or T.max() > p.max_thrust:                # saturated: drop yaw first, keep the body upright
            T = self.unmix @ np.array([max(total, 0.0), tq[0], tq[1], 0.0])
        return np.clip(T / p.max_thrust, 0.0, 1.0)
