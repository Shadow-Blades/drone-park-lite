"""The score of a flight along a line (sim/path_score.py): faster is better, any crash is worse than any finish, and
only the line itself counts (the owner, 2026-12-09: "the more speed it can achieve (must complete the full route
without any crash), the better")."""
import numpy as np
import pytest

from sim import path_score as ps
from sim.path_score import PathScore

DT = 0.05


def line():
    """20 m straight, a vertical loop of radius 2 m, 20 m straight: its points 5 cm apart."""
    a = np.linspace(-np.pi / 2, 1.5 * np.pi, 600)
    loop = np.stack([20 + 2 * np.cos(a), np.zeros_like(a), 4 + 2 * np.sin(a)], axis=1)
    run_in = np.stack([np.linspace(0, 20, 400, endpoint=False), np.zeros(400), np.full(400, 2.0)], axis=1)
    run_out = np.stack([np.linspace(20, 40, 400)[1:], np.zeros(399), np.full(399, 2.0)], axis=1)
    return np.vstack([run_in, loop, run_out])


def flown(P, speed, until=1.0, aside=(0.0, 0.0, 0.0)):
    """Where a flight at this speed along P is, step by step, up to the share until of the line."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0.0, until * s[-1] / speed + DT, DT)
    q = np.minimum(speed * t, until * s[-1])
    return np.stack([np.interp(q, s, P[:, k]) for k in range(3)], axis=1) + np.asarray(aside)


def score(P, where, crash_at_end=False, budget=600.0):
    sc = PathScore(P, budget)
    for k, p in enumerate(where):
        sc.step(p, DT, crash=crash_at_end and k == len(where) - 1)
    return sc


def test_faster_finished_flights_score_more():
    P = line()
    slow, fast = score(P, flown(P, 2.0)), score(P, flown(P, 6.0))
    assert slow.finished and fast.finished
    assert fast.total > slow.total
    t_slow, t_fast = len(flown(P, 2.0)) * DT, len(flown(P, 6.0)) * DT
    assert fast.total - slow.total == pytest.approx(ps.PER_S * (t_slow - t_fast), abs=0.6)   # 0.5 a second saved


def test_any_crash_scores_less_than_any_finish():
    """Even the slowest finish a flight of a line under 600 s allows beats a fast crash at the very end."""
    P = line()
    L = PathScore(P).length
    slowest = score(P, flown(P, L / 595.0))
    crash = score(P, flown(P, 8.0, until=0.99), crash_at_end=True)
    assert slowest.finished and not crash.finished and crash.parts["end"] == ps.CRASH
    assert crash.total < slowest.total


def test_cutting_across_the_loop_earns_nothing():
    """Straight on past the loop's foot instead of round it: no progress past the loop's first 2 m (as far as it
    stays within 1 m of the loop), and once over 1 m from it, it has left the line: that ends it as a crash does, so
    no finish, though it gets to the line's end."""
    P = line()
    to_loop = flown(P, 4.0, until=20.0 / PathScore(P).length)
    on = np.stack([np.linspace(20.1, 40, 200), np.zeros(200), np.full(200, 2.0)], axis=1)
    cut = score(P, np.vstack([to_loop, on]))
    assert not cut.finished and cut.lost and cut.parts["end"] == ps.CRASH
    assert 19.5 < cut.along < 22.2                                     # 2 m into the loop at most, then nothing
    assert cut.total < score(P, flown(P, 4.0)).total


def test_leaving_the_line_ends_the_flight_as_a_crash_does():
    """More than LOST (1 m) from its stretch of the line: -200, as for a crash, and nothing after it. So a flight that
    wanders off can't run up a cost without end, and wandering is never better than crashing (2026-12-09: a reckless
    flight far off the line had scored -7556)."""
    P = line()
    where = flown(P, 4.0, until=0.3)
    drift = where[-1] + np.outer(np.linspace(0.05, 1.5, 30), [0.0, 1.0, 0.0])      # sideways, off the line
    sc = score(P, np.vstack([where, drift]))
    assert sc.lost and sc.ended and not sc.finished and sc.parts["end"] == ps.CRASH
    assert ps.LOST < sc.off < ps.LOST + 0.06                           # ended the step it was over 1 m off
    total = sc.total
    for p in drift[-1] + np.outer(np.linspace(0.0, 30.0, 200), [0.0, 1.0, 0.0]):   # far off, 10 s more
        assert sc.step(p, DT) == 0.0
    assert sc.total == total
    assert sc.total < score(P, flown(P, PathScore(P).length / 595.0)).total       # below the slowest finish


def test_off_the_line_costs_by_the_square():
    P = line()
    on, off30, off60 = (score(P, flown(P, 3.0, aside=(0.0, y, 0.0))) for y in (0.0, 0.3, 0.6))
    T = -on.parts["time"] / ps.PER_S                                    # s until it finished
    assert on.parts["off line"] == pytest.approx(0.0, abs=0.05)         # on the line: 2.5 cm from a point at most
    assert off30.parts["off line"] == pytest.approx(-T, rel=0.01)        # 30 cm off: 1 point a second
    assert off60.parts["off line"] == pytest.approx(-4 * T, rel=0.01)    # twice as far: four times the cost
    assert on.total > off30.total > off60.total


def test_nothing_counts_after_the_end():
    P = line()
    sc = score(P, flown(P, 5.0))
    total = sc.total
    assert sc.finished and sc.parts["end"] == ps.FINISH
    for p in flown(P, 5.0)[::-1][:40]:                                # and back along it, and a crash
        assert sc.step(p, DT, crash=True) == 0.0
    assert sc.total == total


def test_on_a_line_that_takes_long_the_slowest_finish_still_beats_any_crash():
    """Since 2026-12-16 a flight is not cut short at 600 s: the whole-park route is one flight of over 20 minutes. A
    line whose flight may last B s (its budget: sim/doodle.line_budget, the same at every pace) is finished for
    B / 2 - 100, so the slowest finish it allows still beats a crash at the very end, and of two finishes the faster
    still scores more. Up to 600 s the finish is 200 as it always was."""
    P = line()
    L = PathScore(P).length
    assert PathScore(P).finish == PathScore(P, 300.0).finish == PathScore(P, 600.0).finish == ps.FINISH
    B = 2400.0
    assert PathScore(P, B).finish == pytest.approx(0.5 * B - 100.0)
    slowest = score(P, flown(P, L / (B - 5.0)), budget=B)
    quicker = score(P, flown(P, L / 900.0), budget=B)
    crash = score(P, flown(P, 8.0, until=0.99), crash_at_end=True, budget=B)
    assert slowest.finished and quicker.finished and not crash.finished
    assert crash.total < slowest.total < quicker.total
    assert slowest.total >= L - 100.0                                   # at least L - 100, as on a short line
