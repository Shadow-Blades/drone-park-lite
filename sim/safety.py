"""Safety filter: altitude ceiling and horizontal geofence limits."""
from __future__ import annotations

import numpy as np

from .quad import G


class AltitudeFence:
    """Never let the drone go above the ceiling.

    With the motors throttled to zero the drone can slow its climb at most at 1 g. If the current
    climb rate would carry it past (ceiling - margin) even when braking that hard, the filter
    takes over the vertical axis and brakes. Sideways control is left to the brain.
    """

    def __init__(self, ceiling: float, margin: float = 1.0, lag_s: float = 0.15):
        self.ceiling = ceiling
        self.margin = margin
        self.lag_s = lag_s  # the thrust takes time to swing (attitude lag), so start braking earlier

    def __call__(self, pos: np.ndarray, vel: np.ndarray, acc_cmd: np.ndarray) -> tuple[np.ndarray, bool]:
        limit = self.ceiling - self.margin
        vz = vel[2]
        coast = vz * vz / (2 * G) + vz * self.lag_s if vz > 0 else 0.0
        if pos[2] + coast >= limit - 0.5:
            out = acc_cmd.copy()
            # Brake if still climbing, otherwise just don't climb.
            out[2] = -G if vz > 0 else min(out[2], 0.0)
            return out, True
        return acc_cmd, False


class SoftCeiling:
    """The ceiling rule for the real drone (DECISIONS 32): never above the ceiling (minus a margin).

    The old rule braked by cutting all thrust (-1 g), fine for the point-mass drone; the real one then falls.
    This one blends the vertical command into a firm, smooth brake that stops it below the limit, and never asks
    for less than -0.6 g. Sideways control is left to the brain.
    """
    def __init__(self, ceiling: float, margin: float = 0.5):
        self.limit = ceiling - margin

    def __call__(self, pos: np.ndarray, vel: np.ndarray, acc_cmd: np.ndarray) -> tuple[np.ndarray, bool]:
        gap, vz = self.limit - pos[2], vel[2]
        v_ok = np.sqrt(2.0 * 0.5 * G * max(gap, 0.0))          # never climbing faster than it can stop from
        allowed = max(3.0 * (v_ok - vz), -0.8 * G)
        if acc_cmd[2] > allowed:
            out = acc_cmd.copy()
            out[2] = allowed
            return out, True
        return acc_cmd, False


class SoftGeofence:
    """The area rule for the real drone (DECISIONS 34): never out of the flying area (minus a margin), like PX4's
    geofence. Towards an edge it may never be faster than it can still stop from (braking at brake m/s^2); when it
    is, the sideways command turns into a brake of up to max_brake. Along the edge it flies freely. The brain senses
    the fence (sim/quad_flight.py) and pays a little whenever this steps in, so it learns to keep away instead.
    """
    def __init__(self, bounds, margin: float = 3.0, brake: float = 6.0, max_brake: float = 12.0, budget: float = 13.0):
        b = np.asarray(bounds, float)
        self.lo, self.hi = b[:2] + margin, b[2:] - margin
        self.brake, self.max_brake = brake, max_brake
        self.budget = budget                  # sideways acceleration the tilt limit allows: the brake comes first

    def _limit(self, gap: float, v_toward: float) -> float:
        """Highest acceleration allowed towards an edge gap metres away, moving towards it at v_toward."""
        v_ok = np.sqrt(2.0 * self.brake * max(gap, 0.0))
        back = 4.0 * max(-gap, 0.0)                                   # past the line: a spring pushes it back in
        return float(max(3.0 * (v_ok - v_toward) - back, -self.max_brake))

    def __call__(self, pos: np.ndarray, vel: np.ndarray, acc_cmd: np.ndarray) -> tuple[np.ndarray, bool]:
        out, braking = acc_cmd, []
        for k in range(2):
            up = self._limit(self.hi[k] - pos[k], vel[k])            # towards the high edge
            down = -self._limit(pos[k] - self.lo[k], -vel[k])        # towards the low edge
            if out[k] > up or out[k] < down:
                if not braking:
                    out = out.copy()
                out[k] = float(np.clip(out[k], down, up)) if down <= up else 0.5 * (down + up)
                braking.append(k)
        if len(braking) == 1:                                        # the other way gives way to the brake
            k, o = braking[0], 1 - braking[0]
            room = np.sqrt(max(self.budget ** 2 - out[k] ** 2, 0.0))
            out[o] = float(np.clip(out[o], -room, room))
        return out, bool(braking)
