"""Runtime safety monitor: validates clearance/bounds before flight and brakes/holds if needed during flight."""
from __future__ import annotations

import numpy as np

from . import body as bd

LOOK = 0.4            # s: lookahead horizon
BRAKE = 0.03          # m: predicted body gap below which braking starts
BRAKE_SHARE = 0.5     # fraction of nominal route clearance
SLOWEST = 0.3         # minimum clock rate while braking
STOP_OFF = 1.0        # m: off-path limit before safety hold
HOLD_S = 3.0          # s: hold duration before ending stopped flight
EDGE = 3.0            # m inside flying bounds
CEILING = 0.3         # m below ceiling


class SafetyMonitor:
    def __init__(self, field, world, plan):
        self.field, self.world, self.plan = field, world, plan
        self.stop_at, self.stop_t, self.why = None, None, ""
        self.cap = 1.0
        self.brakes = 0
        self.off = 0.0
        self.done_now = False

    @staticmethod
    def checks(F, plan, restrictions) -> list:
        from .doodle import LEAST, OFF_GROUND
        w = F.field.w
        P, out = plan.P, []
        b = w.bounds
        inside = bool(np.all((P[:, 0] >= b[0] + 3.5) & (P[:, 0] <= b[2] - 3.5) & (P[:, 1] >= b[1] + 3.5)
                             & (P[:, 1] <= b[3] - 3.5)))
        out.append(("inside the flying area", inside, "3.6 m or more inside its edge"))
        top = float(P[:, 2].max())
        out.append(("under the ceiling", top <= w.ceiling - 0.75, f"highest {top:.1f} m, ceiling {w.ceiling:.0f} m"))
        gz = w.ground_z(P)
        low = float((P[:, 2] - gz).min())
        out.append(("off the ground", low >= OFF_GROUND - 0.01, f"lowest {low:.2f} m above it"))
        h = restrictions.number("max_height")
        if h is not None:
            hi = float((P[:, 2] - gz).max())
            out.append(("under the height limit", hi <= h + 0.05, f"highest {hi:.1f} m above the ground, limit {h:g}"))
        gap = float(F.clear.min()) if len(F.clear) else 0.0
        out.append(("clear of everything", gap >= LEAST - bd.REACH - 0.005,
                    f"never closer than {100 * gap:.0f} cm (its ball to anything, on the line)"))
        out.append(("the whole line flown", bool(F.ok), "it flies to the end" if F.ok else
                    "no opening wide enough somewhere: it stops before it"))
        top_v = float(plan.v.max())
        cap_v = restrictions.number("max_speed")
        out.append(("speed", cap_v is None or top_v <= cap_v + 1e-6,
                    f"top {top_v:.1f} m/s" + (f", limit {cap_v:g}" if cap_v is not None else "")))
        f = plan.acc + np.array([0.0, 0.0, 9.81])
        n = np.linalg.norm(f, axis=1)
        tilt = np.degrees(np.arccos(np.clip(f[:, 2] / np.maximum(n, 1e-9), -1, 1)))
        out.append(("lean within the controller's", bool(tilt.max() <= 55.0 + 1e-6),
                    f"at most {tilt.max():.0f} degrees planned (its cap is 55)"))
        return out

    def stopped(self) -> bool:
        return self.stop_at is not None

    def stop(self, env, why: str):
        if self.stop_at is None:
            self.stop_at, self.stop_t, self.why = env.state.pos.copy(), env.t, why

    def done(self, env) -> bool:
        return self.stop_at is not None and env.t >= self.stop_t + HOLD_S

    def nearest(self, pos, tm) -> int:
        p = self.plan
        i = min(int(np.searchsorted(p.t, tm)), len(p.P) - 1)
        lo, hi = max(i - 200, 0), min(i + 201, len(p.P))
        return lo + int(np.argmin(np.sum((p.P[lo:hi] - pos) ** 2, axis=1)))

    def off_line(self, pos, tm) -> float:
        return float(np.linalg.norm(self.plan.P[self.nearest(pos, tm)] - pos))

    def watch(self, env, pilot, still: bool):
        self.cap = 1.0
        if self.stop_at is not None:
            return
        s, p, w = env.state, self.plan, self.world
        self.off = self.off_line(s.pos, pilot.tm)
        b = w.bounds
        if not (b[0] + EDGE <= s.pos[0] <= b[2] - EDGE and b[1] + EDGE <= s.pos[1] <= b[3] - EDGE):
            return self.stop(env, "at the edge of the flying area")
        if s.pos[2] > w.ceiling - CEILING:
            return self.stop(env, "at the ceiling")
        if self.off > STOP_OFF:
            return self.stop(env, f"{self.off:.1f} m off the line")
        if still:
            return
        tm, rate = pilot.tm, pilot.rate
        e = s.pos - p.at(p.P, tm)
        de = s.vel - p.at(p.vel, tm) * rate
        q = p.at(p.P, tm + LOOK * rate) + e + de * LOOK
        gap = float(self.field.dist(q)[0]) - bd.REACH
        if gap < BRAKE:
            j = min(int(np.searchsorted(p.t, tm + LOOK * rate)), len(p.clear) - 1)
            own = float(p.clear[j])
            if gap < BRAKE_SHARE * own or gap < 0.0:
                self.cap = float(np.clip(gap / max(BRAKE_SHARE * own, 1e-3), SLOWEST, 1.0))
                self.brakes += 1
