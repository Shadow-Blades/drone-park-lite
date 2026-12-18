"""The score of a flight along a drawn line: its reward, step by step, for judging flights and for training a brain.

The owner (2026-12-09), on the FPV park's routes: "let the drone fly following them. the more speed it can achieve
(must complete the full route without any crash), the better. reward system check based on this new path".

Every step of the flying brain (20 Hz), from the truth:
    along     +1 point per metre flown along the line. Progress is measured on the line itself, from where it had got
              to, up to AHEAD metres on, and only while it is within NEAR of the line: cutting across a loop, or past a
              stretch, earns nothing, and the line's loops and crossings can't be confused
    time      -0.5 a second: the same line flown faster scores more
    off line  -(off / 0.3 m)^2 a second, off measured to that same stretch of the line: 3 cm off costs 0.01 a
              second, 30 cm 1, 60 cm 4
Once, at the end:
    finished  +200, on reaching the line's end (within END metres of it, along it); more on a line whose flight may
              last over 600 s (below)
    crash     -200: touching anything, the ground, or leaving the flying area ends the flight
    lost      -200 too: more than LOST from its stretch of the line, it has left the line, and that ends the flight
              as a crash does. So the score is bounded, and wandering off is never better than crashing

So a line L metres long flown to its end in T seconds scores about L - 0.5 T + 200, less what it spent off the line.
Faster is better. A flight of a line lasts at most its budget B (sim/doodle.line_budget: the slowest of its paces'
time limits, at least 600 s), and the finish is worth max(200, B / 2 - 100), the same at every pace. So a finished
flight scores at least L - 100 less its time off the line, a crash or a lost line at most L - 200, and a flight that
runs out of time less than a finish: a finished flight beats them all unless it spent over 100 points off the line
(10 s at 95 cm off, every second of it). Up to B = 600 s (every line once a flight lasted at most 600 s) the finish is
200 as it always was; the FPV park's whole route, a flight of its own since 2026-12-16 (over 20 minutes), finishes
for more. tools/path_score_check.py checks this on every park line.
"""
from __future__ import annotations

import numpy as np

PER_M = 1.0              # points per metre along the line
PER_S = 0.5              # points lost per second
OFF_M = 0.30             # m off the line that costs 1 point a second (the cost grows with the square)
FINISH = 200.0           # points for reaching the end
CRASH = -200.0           # points for a crash, which ends the flight
NEAR = 1.0               # m: progress counts only this close to the line
LOST = 1.0               # m: further than this from its stretch of the line, it has left the line (a failed flight)
AHEAD = 2.5              # m along the line searched past where it had got to, each step (30 m/s x 0.05 s + 1 m)
BACK = 1.0               # m searched behind it
END = 0.5                # m from the end along the line that counts as there


class PathScore:
    """Scores one flight of the line P (points along it, (n, 3), a few cm apart): call step() once per brain step."""

    def __init__(self, P, budget_s: float = 600.0):
        """budget_s: the longest a flight of this line may last (s): the finish is worth max(FINISH, budget_s / 2 -
        100), so that even the slowest finish beats every crash."""
        self.P = np.asarray(P, float)
        self.finish = max(FINISH, PER_S * budget_s - 100.0)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]
        self.length = float(self.s[-1])
        self.i = 0                       # how far along it has got (an index into P)
        self.total, self.finished, self.ended, self.lost = 0.0, False, False, False
        self.parts = {"along": 0.0, "time": 0.0, "off line": 0.0, "end": 0.0}
        self.last = dict(self.parts)     # this step's
        self.off = 0.0

    @property
    def along(self) -> float:
        """m along the line it has got to."""
        return float(self.s[self.i])

    def step(self, pos, dt: float, crash: bool = False) -> float:
        """This step's points: pos is where it is now, dt the step's length (s), crash whether the flight just ended
        in one. Once the line is finished, or the flight has crashed or left the line (lost), every later step
        scores 0."""
        if self.ended:
            self.last = {k: 0.0 for k in self.parts}
            return 0.0
        s, i = self.s, self.i
        lo = int(np.searchsorted(s, s[i] - BACK))
        hi = int(np.searchsorted(s, s[i] + AHEAD, side="right"))
        d = np.linalg.norm(self.P[lo:hi] - np.asarray(pos, float), axis=1)
        j = lo + int(np.argmin(d))
        self.off = float(d.min())
        gain = 0.0
        if self.off <= NEAR and j > i:
            gain, self.i = float(s[j] - s[i]), j
        r = {"along": PER_M * gain, "time": -PER_S * dt, "off line": -((self.off / OFF_M) ** 2) * dt, "end": 0.0}
        if crash:
            r["end"], self.ended = CRASH, True
        elif self.off > LOST:
            r["end"], self.ended, self.lost = CRASH, True, True
        elif self.along >= self.length - END:
            r["end"], self.finished, self.ended = self.finish, True, True
        for k, x in r.items():
            self.parts[k] += x
        self.last = r
        step = float(sum(r.values()))
        self.total += step
        return step
