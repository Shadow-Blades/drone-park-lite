"""The real drone's flight physics (DECISIONS 32): a rigid body on 4 separately driven propellers.

Replaces the point-mass model (sim/drone.py, where "thrust" was one vector that swung towards the command). Here:

  - each propeller is its own motor: commanded 0..1 of its full thrust, spinning up and down with its own lag
    (slower down than up: no active braking). Thrust grows with the square of its speed.
  - the body is rigid, with its real weight spread (inertia), so uneven thrust tips it: two motors off on one side
    and it flips, the running side going up. Yaw comes only from the propellers' drag torque (diagonal pairs spin
    the same way), so yaw is weak, as on a real quad.
  - air: drag on the body (more from above than from the front), the propellers' own drag sideways (rotor drag),
    less thrust when climbing fast into its own downwash and more when sinking, the ground cushion close to the
    ground, and wind (steady + gusts) that it flies through.

Frames: world x east, y north, z up. Body x forward (the nose, where the depth camera looks), y left, z up (along the
thrust). Attitude is the quaternion (w, x, y, z) turning body vectors into world vectors.

Motors, seen from above:   0 front-left (spins clockwise)      1 front-right (anticlockwise)
                           3 back-left (anticlockwise)         2 back-right (clockwise)
Numbers from HARDWARE.md: 5-inch frame, 225 mm motor to motor, camera version 850-950 g, 4 x 1.3-1.6 kg thrust.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

G = 9.81
RHO = 1.225                              # air density, kg/m^3
ARM = 0.0795                             # m: each motor sits this far forward/back and left/right of the centre
MOTOR_XY = np.array([[ARM, ARM], [ARM, -ARM], [-ARM, -ARM], [-ARM, ARM]])
SPIN = np.array([1.0, -1.0, 1.0, -1.0])  # clockwise (seen from above) props push the body anticlockwise (+z)


@dataclass
class QuadParams:
    mass: float = 1.15                       # kg: camera version with its battery (850-950 g) + the lidar (265 g)
    inertia: tuple = (2.4e-3, 3.0e-3, 4.6e-3)  # kg m^2 about body x, y, z (motors far out, battery and lidar central)
    max_thrust: float = 14.0                 # N per motor at full speed (1.43 kg)
    motor_tau_up: float = 0.030              # s: how fast a motor spins up...
    motor_tau_down: float = 0.035            # ...and down (active ESC braking / Damped Light; unbraked ~50 ms)
    torque_ratio: float = 0.012              # m: yaw torque per newton of thrust (propeller drag)
    drag_area: tuple = (0.018, 0.018, 0.040)  # m^2, drag coefficient x area facing body x, y, z
    rotor_drag: float = 0.25                 # N per m/s of sideways air, at hover thrust (the props' "H-force")
    pitch_speed: float = 45.0                # m/s: air speed through the props at which they stop pushing
    prop_radius: float = 0.065               # m (5.1-inch propellers)
    rot_drag: tuple = (3e-5, 3e-5, 1.2e-4)   # N m s^2: the air slows any spin (with two props left it spins at
                                             # about 30 rad/s, as measured by Mueller and D'Andrea, ETH 2014)
    health: tuple = (1.0, 1.0, 1.0, 1.0)     # share of each motor's thrust that works (0 = dead)

    @property
    def hover_thrust(self) -> float:
        return self.mass * G


@dataclass
class QuadState:
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    rates: np.ndarray = field(default_factory=lambda: np.zeros(3))      # body angular velocity, rad/s
    rotor: np.ndarray = field(default_factory=lambda: np.zeros(4))      # each motor's speed, 0..1 of full
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3))        # last world acceleration (for the IMU)

    def R(self) -> np.ndarray:
        return quat_matrix(self.quat)

    @property
    def tilt_deg(self) -> float:
        """Angle between the body's up axis and straight up."""
        return float(np.degrees(np.arccos(np.clip(self.R()[2, 2], -1.0, 1.0))))


def quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def hover_command(p: QuadParams) -> np.ndarray:
    """Each motor's command (0..1 of full thrust) that holds a level hover, all motors healthy."""
    return np.full(4, p.hover_thrust / (4 * p.max_thrust))


def thrusts(s: QuadState, p: QuadParams) -> np.ndarray:
    """Each motor's thrust right now (N), before the air effects."""
    return p.max_thrust * np.asarray(p.health) * s.rotor ** 2


def step(s: QuadState, cmd: np.ndarray, dt: float, p: QuadParams, wind=np.zeros(3), ground_gap: float = np.inf,
         thrust_gain: float = 1.0, extra_force=None):
    """Advance the drone by dt (keep dt <= 2 ms). cmd: each motor's commanded share of full thrust, 0..1.
    ground_gap: height of the propellers above whatever is right below them (for the ground cushion).
    thrust_gain, extra_force (world, N): its own downwash near a ceiling or a wall (sim/air.py)."""
    cmd = np.clip(np.asarray(cmd, float), 0.0, 1.0)
    want = np.sqrt(cmd) * (np.asarray(p.health) > 0.0)    # thrust grows with speed squared; a dead motor stays still
    tau = np.where(want > s.rotor, p.motor_tau_up, p.motor_tau_down)
    s.rotor = s.rotor + (want - s.rotor) * np.minimum(dt / tau, 1.0)
    T = thrusts(s, p)
    R = quat_matrix(s.quat)
    air_b = R.T @ (s.vel - wind)                          # the air the body flies through, in its own axes
    # Climbing into its own downwash pushes less, sinking more (until it falls into its own wake: capped).
    T = T * float(np.clip(1.0 - air_b[2] / p.pitch_speed, 0.3, 1.25))
    if ground_gap < 1.0:                                  # ground cushion, within about 1 m
        T = T * min(1.0 + 0.15 * (p.prop_radius / max(ground_gap, 0.02)) ** 2, 1.25)
    T = T * thrust_gain
    total = float(T.sum())
    # Forces (body axes): thrust up, body drag against the air, the props' sideways drag.
    drag_b = -0.5 * RHO * np.asarray(p.drag_area) * np.abs(air_b) * air_b
    rotor_b = -p.rotor_drag * (total / p.hover_thrust) * np.array([air_b[0], air_b[1], 0.0])
    f_world = R @ (np.array([0.0, 0.0, total]) + drag_b + rotor_b)
    if extra_force is not None:
        f_world = f_world + extra_force
    s.acc = f_world / p.mass + np.array([0.0, 0.0, -G])
    # Moments (body axes): uneven thrust tips it, propeller drag yaws it.
    I = np.asarray(p.inertia)
    w = s.rates
    tq = np.array([float(MOTOR_XY[:, 1] @ T), float(-MOTOR_XY[:, 0] @ T), float(p.torque_ratio * (SPIN @ T))])
    tq = tq - np.asarray(p.rot_drag) * w * np.abs(w)
    s.rates = w + dt * (tq - np.cross(w, I * w)) / I
    # Semi-implicit Euler: new speeds move the body.
    s.vel = s.vel + dt * s.acc
    s.pos = s.pos + dt * s.vel
    s.quat = _turn(s.quat, s.rates, dt)
    return total


def _turn(q, w, dt):
    """Rotate the attitude by body rates w over dt."""
    a = float(np.linalg.norm(w)) * dt
    if a < 1e-12:
        return q
    ax = w / np.linalg.norm(w) * np.sin(a / 2)
    dq = np.array([np.cos(a / 2), *ax])
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = dq
    out = np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                    w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])
    return out / np.linalg.norm(out)


def random_params(rng, base: QuadParams | None = None, *, faults: bool = True,
                  mix: tuple = (0.10, 0.05, 0.05)) -> QuadParams:
    """A different body every flight: weight (a payload or not), weight spread, motor strength and speed, drag,
    and sometimes damage: one weak motor, one dead motor, or two opposite motors dead, with the shares in mix."""
    b = base or QuadParams()
    k = float(rng.uniform(0.85, 1.25))
    health = np.ones(4)
    if faults:
        u = rng.random()
        weak, one, two = mix
        if u < weak:
            health[rng.integers(4)] = rng.uniform(0.5, 0.9)           # one weak motor
        elif u < weak + one:
            health[rng.integers(4)] = 0.0                              # one motor dead
        elif u < weak + one + two:
            i = int(rng.integers(2))
            health[[i, i + 2]] = 0.0                                   # two opposite motors dead
    return replace(b, mass=b.mass * k, inertia=tuple(np.asarray(b.inertia) * k * rng.uniform(0.85, 1.15, 3)),
                   max_thrust=b.max_thrust * rng.uniform(0.9, 1.1),
                   motor_tau_up=b.motor_tau_up * rng.uniform(0.7, 1.3),
                   motor_tau_down=b.motor_tau_down * rng.uniform(0.7, 1.3),
                   drag_area=tuple(np.asarray(b.drag_area) * rng.uniform(0.7, 1.3)),
                   rotor_drag=b.rotor_drag * rng.uniform(0.7, 1.3), health=tuple(health))
