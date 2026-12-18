"""Trajectory execution engine: flies a prepared plan through QuadFlightEnv with SafetyMonitor."""
from __future__ import annotations

import numpy as np

from . import body as bd
from .doodle import DoodlePilot, flight_options, line_budget
from .monitor import SafetyMonitor
from .path_score import PathScore


class Flight:
    def __init__(self, env, spec: dict, F, plan, watch: bool = True):
        self.env, self.spec, self.F, self.plan = env, spec, F, plan
        opts = flight_options(spec, F, plan)
        env.reset(seed=int(spec["seed"]), options=opts)
        self.monitor = SafetyMonitor(F.field, env.world, plan) if watch else None
        self.pilot = DoodlePilot(plan, getattr(plan, "calm", 1.0), self.monitor)
        self.score = PathScore(plan.P, line_budget(F))
        self.top, self.worst, self.gap_min, self.gap_at = 0.0, 0.0, np.inf, None
        self.off_sum, self.n = 0.0, 0
        self.result, self.info, self.action, self.reward = "", {}, np.zeros(4), 0.0

    @property
    def over(self) -> bool:
        return bool(self.result)

    def step(self):
        env, pilot, mon = self.env, self.pilot, self.monitor
        self.action = pilot(env)
        _, _, term, trunc, info = env.step(self.action)
        self.info = info
        pos = env.state.pos
        self.reward = self.score.step(pos.copy(), env.cfg.dt, crash=bool(term))
        self.top = max(self.top, float(np.linalg.norm(env.state.vel)))
        off = mon.off if mon is not None else self.score.off
        self.worst = max(self.worst, off)
        self.off_sum += off
        self.n += 1
        gap = float(self.F.field.dist(pos)[0]) - bd.REACH
        if gap < self.gap_min:
            self.gap_min, self.gap_at = gap, pos.copy()
        if term or trunc:
            self.result = info["crash"] or "time up"
        elif self.score.lost:
            self.result = "left the line"
        elif pilot.finished:
            self.result = "path done"
        elif pilot.done:
            self.result = f"stopped safely: {mon.why}"

    def run(self, on_step=None) -> dict:
        while not self.over:
            self.step()
            if on_step:
                on_step(self)
        return self.report()

    def report(self) -> dict:
        env, pilot, mon = self.env, self.pilot, self.monitor
        crash = "" if self.result == "path done" else self.result
        return {"ok": not crash, "crash": crash, "result": self.result, "pos": env.state.pos.copy(), "t": env.t,
                "along": pilot.s, "wind": env.wind.kind, "off_mean": self.off_sum / max(self.n, 1),
                "off_max": self.worst, "gap_min": self.gap_min, "gap_at": self.gap_at, "top_speed": self.top,
                "score": self.score.total, "score_parts": dict(self.score.parts), "finished": self.score.finished,
                "brakes": mon.brakes if mon else 0,
                "stopped": mon.why if mon and mon.stop_at is not None else ""}


def fly_prepared(env, prep, watch: bool = True, on_step=None) -> dict:
    return Flight(env, prep.spec, prep.F, prep.plan, watch=watch).run(on_step)
