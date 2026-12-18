"""Flight capability descriptors and built-in operating envelope."""
from __future__ import annotations

from dataclasses import dataclass

GROUPS = {
    "safety": "keeping itself in the air",
    "flying": "moving along the line",
    "attitude": "how it points",
}


@dataclass(frozen=True)
class Capability:
    name: str
    group: str
    words: str
    made: str
    essential: bool = False
    limit: str | None = None
    needs: tuple = ()


CAPABILITIES: dict[str, Capability] = {}


def register(c: Capability) -> Capability:
    if c.group not in GROUPS:
        raise ValueError(f"group is one of {', '.join(GROUPS)}")
    if c.name in GROUPS:
        raise ValueError(f"{c.name} is a group's name")
    CAPABILITIES[c.name] = c
    return c


_PILOT = "the waypoint pilot (sim/doodle.py) using built-in dynamics limits"
register(Capability("stabilize", "safety", "keeps itself level and steady in wind",
                    "the classic upright flight controller (sim/controller.py)", essential=True))
register(Capability("hover", "safety", "holds position at hover points and on safety stops",
                    "the line pilot position-hold controller", essential=True))
register(Capability("climb", "flying", "goes up", _PILOT, limit="max_climb"))
register(Capability("descend", "flying", "goes down", _PILOT, limit="max_sink"))
register(Capability("speed", "flying", "flies along the line within room and controller limits", _PILOT,
                    limit="max_speed"))
register(Capability("turn", "flying", "banks smoothly through turns", _PILOT, limit="max_side"))
register(Capability("tilt", "attitude", "leans into accelerations within controller tilt bounds", _PILOT,
                    limit="max_tilt"))
register(Capability("drift", "attitude", "aims the nose at points of interest along the path",
                    "the line pilot's yaw tracker"))


class Library:
    """Built-in capability metadata."""

    def __init__(self):
        self.caps = CAPABILITIES

    def words(self) -> str:
        return "built-in classic controller limits"

    def describe(self) -> list:
        return [{"name": c.name, "group": c.group, "words": c.words, "made": c.made,
                 "essential": c.essential, "limit": c.limit} for c in self.caps.values()]


def load_library() -> Library:
    return Library()
