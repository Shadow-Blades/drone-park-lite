"""Trajectory preparation: path clearance fitting, speed profile planning, and pre-flight safety checks."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .capabilities import CAPABILITIES, Library, load_library
from .doodle import PACES, Fit, fit, line_budget
from .monitor import SafetyMonitor
from .quad import G
from .restrictions import Restrictions, pace_of


@dataclass
class Prepared:
    spec: dict
    restrictions: Restrictions
    F: Fit
    plan: object
    checks: list = field(default_factory=list)
    uses: list = field(default_factory=list)
    unused: list = field(default_factory=list)
    seconds: float = 0.0
    library: str = ""

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    @property
    def pace(self) -> str:
        return pace_of(self.restrictions)

    def summary(self) -> dict:
        p = self.plan
        return {"name": self.spec.get("name"), "ok": self.ok, "pace": self.pace,
                "restrictions": self.restrictions.to_dict(), "restricted": self.restrictions.words(),
                "length_m": round(p.length, 1), "time_s": round(p.time, 1),
                "top_speed": round(float(p.v.max()), 1),
                "closest_m": round(float(self.F.clear.min()), 3) if len(self.F.clear) else None,
                "checks": [{"what": w, "ok": bool(ok), "words": t} for w, ok, t in self.checks],
                "uses": [{"what": w, "words": t} for w, t in self.uses],
                "unused": [{"what": w, "why": t} for w, t in self.unused],
                "notes": list(self.F.notes), "seconds": round(self.seconds, 1), "library": self.library}


def interpret(world, spec: dict, restrictions: Restrictions) -> Fit:
    return fit(world, spec, height=restrictions.number("max_height"))


def limits_for(restrictions: Restrictions) -> dict:
    lim = dict(restrictions.numbers)
    lim["drift"] = restrictions.allows("drift")
    return lim


def plan_flight(F: Fit, restrictions: Restrictions):
    cls = PACES[pace_of(restrictions)]
    return cls(F, None, limits=limits_for(restrictions))


def _uses(plan, r: Restrictions):
    out, h = [], float(plan.s[1] - plan.s[0]) if len(plan.s) > 1 else 0.05
    v, T = plan.v, plan.T
    up = v * T[:, 2]
    if (up > 0.3).any():
        out.append(("climb", f"up to {up.max():.1f} m/s, on {h * (up > 0.3).sum():.0f} m of the line"))
    if (up < -0.3).any():
        out.append(("descend", f"up to {-up.min():.1f} m/s, on {h * (up < -0.3).sum():.0f} m"))
    out.append(("speed", f"top {v.max():.1f} m/s, {plan.length / max(plan.time, 1e-9):.1f} on average"))
    side = plan.acc - np.sum(plan.acc * T, axis=1)[:, None] * T
    out.append(("turn", f"up to {np.linalg.norm(side, axis=1).max() / G:.1f} g sideways"))
    f = plan.acc + np.array([0.0, 0.0, G])
    c = f[:, 2] / np.maximum(np.linalg.norm(f, axis=1), 1e-9)
    tilt = np.degrees(np.arccos(np.clip(c, -1, 1)))
    out.append(("tilt", f"up to {tilt.max():.0f} degrees from level"))
    if plan.look is not None:
        n = int((~np.isnan(plan.look[:, 0])).sum())
        if n:
            out.append(("drift", f"nose kept on target for {h * n:.0f} m"))
    if plan.stops:
        out.append(("hover", f"{len(plan.stops)} hover point{'s' * (len(plan.stops) != 1)}, "
                             f"{sum(d for _, d, _ in plan.stops):.0f} s"))
    unused = [(n, r.why_not(n)) for n in CAPABILITIES if not r.allows(n)]
    return out, unused


def prepare(world, spec: dict, restrictions=None, library: Library | None = None) -> Prepared:
    t0 = time.monotonic()
    r = Restrictions.parse(restrictions)
    lib = library if library is not None else load_library()
    F = interpret(world, spec, r)
    line_budget(F)
    plan = plan_flight(F, r)
    plan.calm = 1.0
    uses, unused = _uses(plan, r)
    return Prepared(spec, r, F, plan, SafetyMonitor.checks(F, plan, r), uses, unused, time.monotonic() - t0,
                    lib.words())
