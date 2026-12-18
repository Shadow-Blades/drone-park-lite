"""Flight restrictions: optional speed, tilt, climb, sink, and height bounds."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .capabilities import CAPABILITIES, GROUPS

NUMBERS = {
    "max_speed": ("m/s", 0.5, 30.0, "top speed"),
    "max_tilt": ("degrees", 5.0, 55.0, "lean from level"),
    "max_side": ("m/s²", 0.5, 20.0, "sideways push in turns"),
    "max_climb": ("m/s", 0.2, 20.0, "climb rate"),
    "max_sink": ("m/s", 0.2, 10.0, "sink rate"),
    "max_height": ("m above the ground", 1.0, 120.0, "height"),
}


@dataclass(frozen=True)
class Restrictions:
    off: frozenset = frozenset()
    numbers: tuple = ()
    drawn_speeds: bool = False
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @classmethod
    def parse(cls, d) -> "Restrictions":
        if d is None:
            return cls()
        if isinstance(d, Restrictions):
            return d
        if not isinstance(d, dict):
            raise ValueError("restrictions must be a dict")
        off = set()
        for name in d.get("off", []) or []:
            name = str(name)
            if name in GROUPS:
                if name == "safety":
                    raise ValueError("stabilize and hover keep it in the air: they can't be turned off")
                off.add(name)
                continue
            c = CAPABILITIES.get(name)
            if c is None:
                raise ValueError(f"no capability called {name!r} (available: {', '.join(CAPABILITIES)})")
            if c.essential:
                raise ValueError(f"{name} keeps it in the air: it can't be turned off")
            off.add(name)
        nums = {}
        for k, v in d.items():
            if k in ("off", "drawn_speeds"):
                continue
            if k not in NUMBERS:
                raise ValueError(f"unknown restriction {k!r}")
            if v is None or v == "":
                continue
            unit, lo, hi, _ = NUMBERS[k]
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{k} is a number ({unit})") from None
            if not lo <= x <= hi:
                raise ValueError(f"{k} is {lo:g} to {hi:g} {unit}")
            nums[k] = x
        return cls(frozenset(off), tuple(sorted(nums.items())), bool(d.get("drawn_speeds", False)))

    def number(self, name: str, default=None):
        return dict(self.numbers).get(name, default)

    def allows(self, name: str) -> bool:
        c = CAPABILITIES.get(name)
        if c is None:
            return False
        if c.essential:
            return True
        if name in self.off or c.group in self.off:
            return False
        return all(self.allows(n) for n in c.needs)

    def why_not(self, name: str) -> str:
        if self.allows(name):
            return ""
        c = CAPABILITIES.get(name)
        if c is None:
            return f"there is no {name}"
        if name in self.off:
            return f"{name} is off"
        if c.group in self.off:
            return f"{GROUPS[c.group]} are off"
        bad = [n for n in c.needs if not self.allows(n)]
        return f"it needs {', '.join(bad)}, which is not allowed ({self.why_not(bad[0])})"

    def to_dict(self) -> dict:
        d = {"off": sorted(self.off), **dict(self.numbers)}
        if self.drawn_speeds:
            d["drawn_speeds"] = True
        return d

    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def words(self) -> str:
        out = []
        groups = [g for g in sorted(self.off) if g in GROUPS]
        out += [f"no {GROUPS[g]}" for g in groups]
        out += [f"no {n}" for n in sorted(self.off) if n not in GROUPS and CAPABILITIES[n].group not in groups]
        for k, v in self.numbers:
            unit, _, _, what = NUMBERS[k]
            out.append(f"{what} at most {v:g} {unit}")
        if self.drawn_speeds:
            out.append("as drawn")
        return ", ".join(out) if out else "classic flight"


NONE = Restrictions()
PRESETS = {"fastest": NONE, "drawn": Restrictions(drawn_speeds=True)}


def pace_of(r: Restrictions) -> str:
    return "drawn" if r.drawn_speeds else "fastest"
