"""The air the real drone flies through (DECISIONS 32).

Outdoors, every flight draws its own weather:
    steady wind     calm (0-3 m/s, 40% of flights), breezy (3-7 m/s, 40%) or strong (7-12 m/s, 20%), any direction,
                    10 m up; lower down it is weaker (at 2 m: 77%), higher up stronger (Wind.at)
    gusts           the wind wanders around its mean (random walk pulled back to it), a few seconds per swing
    turbulence      quick small shakes, a third of a second each
    currents        0-3 patches of sinking or rising air (6-20 m across, -4 to +3 m/s): strong downdrafts push it
                    towards the ground, updrafts lift it
Indoors: still air with weak draughts (under 1 m/s), no currents.

Close to surfaces its own downwash matters (from the distances its body would measure to the surface):
    ceiling     under 0.4 m from a ceiling the props suck it up towards it (more thrust)
    walls       under 0.3 m from a wall the disturbed air pulls it sideways towards the wall
(the ground cushion is in sim/quad.py).
"""
from __future__ import annotations

import numpy as np

REF_HEIGHT = 10.0          # m: the height the weather's wind numbers are for (forecasts give the wind 10 m up)


class Wind:
    def __init__(self, rng, *, indoor: bool, bounds=None):
        self.rng = rng
        if indoor:
            u, self.kind = rng.uniform(0.0, 1.0), "draught"
        else:
            r = rng.random()
            lo, hi, self.kind = (0, 3, "calm") if r < 0.4 else (3, 7, "breezy") if r < 0.8 else (7, 12, "strong")
            u = rng.uniform(lo, hi)
        a = rng.uniform(0, 2 * np.pi)
        self.mean = np.array([u * np.cos(a), u * np.sin(a), 0.0])
        self.gust_sd = 0.15 * u + (0.1 if indoor else 0.3)
        self.gust_tau = rng.uniform(1.5, 4.0)
        self.turb_sd = 0.08 * u + (0.05 if indoor else 0.15)
        self.turb_tau = 0.3
        self.gust = rng.normal(0, self.gust_sd, 3) * np.array([1, 1, 0.3])
        self.turb = rng.normal(0, self.turb_sd, 3)
        self.currents = np.zeros((0, 4))                     # x, y, radius, vertical speed
        if not indoor and bounds is not None:
            n = int(rng.integers(0, 4))
            b = np.asarray(bounds, float)
            self.currents = np.column_stack([rng.uniform(b[0], b[2], n), rng.uniform(b[1], b[3], n),
                                             rng.uniform(3.0, 10.0, n), rng.uniform(-4.0, 3.0, n)])

    def step(self, dt: float):
        """Let the gusts and turbulence move on by dt."""
        for name, sd, tau in (("gust", self.gust_sd, self.gust_tau), ("turb", self.turb_sd, self.turb_tau)):
            keep = np.exp(-dt / tau)
            v = getattr(self, name)
            setattr(self, name, keep * v + np.sqrt(1 - keep * keep) * self.rng.normal(0, sd, 3)
                    * (np.array([1, 1, 0.3]) if name == "gust" else 1.0))

    def at(self, pos) -> np.ndarray:
        """The wind right here, now (m/s). Outdoors it grows with height above the ground (a power law, exponent 0.16,
        open rough ground); its numbers are the wind 10 m up, as weather forecasts give it. Every world's ground is
        near z = 0 (the user's models: median 0, within -3.4..+5.6 m)."""
        w = self.mean + self.gust + self.turb
        if self.kind != "draught":
            k = float(np.clip((max(float(pos[2]), 0.3) / REF_HEIGHT) ** 0.16, 0.65, 1.35))
            w = w * np.array([k, k, 1.0])
        if len(self.currents):
            d = np.hypot(self.currents[:, 0] - pos[0], self.currents[:, 1] - pos[1])
            w = w + np.array([0.0, 0.0, float(np.sum(self.currents[:, 3] * np.exp(-(d / self.currents[:, 2]) ** 2)))])
        return w


def near_surface(T_total: float, gaps: dict, R_body: np.ndarray, prop_radius: float = 0.065):
    """Extra thrust share and sideways force (world, N) from its own downwash near a ceiling or walls.
    gaps: body-axis distances to the nearest surface up, front, back, left, right (m)."""
    up = gaps.get("up", np.inf)
    gain = 1.0
    if up < 0.4:
        gain = min(1.0 + 0.15 * (prop_radius / max(up, 0.02)) ** 2 + 0.05, 1.3)
    side = np.zeros(3)
    for name, axis in (("front", (1, 0, 0)), ("back", (-1, 0, 0)), ("left", (0, 1, 0)), ("right", (0, -1, 0))):
        g = gaps.get(name, np.inf)
        if g < 0.3:
            side += np.asarray(axis, float) * 0.05 * T_total * min((prop_radius / max(g, 0.02)) ** 2, 4.0)
    return gain, R_body @ side
