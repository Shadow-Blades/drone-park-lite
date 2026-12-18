"""Cascaded attitude and angular-rate flight controller."""
import numpy as np

from sim import quad as q
from sim.controller import FlightController


def fly(s, p, fc, acc, seconds, yaw_rate=0.0, dt=0.002):
    for _ in range(int(round(seconds / dt))):
        R = s.R()
        q.step(s, fc(acc, yaw_rate, R, s.rates, s.vel), dt, p)
    return s


def start(**kw):
    p = q.QuadParams()
    s = q.QuadState(pos=np.array([0.0, 0.0, 20.0]), **kw)
    s.rotor = np.sqrt(q.hover_command(p))
    return s, p, FlightController(p)


def test_it_holds_a_hover():
    s, p, fc = start()
    fly(s, p, fc, np.zeros(3), 3.0)
    assert np.linalg.norm(s.vel) < 0.1 and s.tilt_deg < 1.0


def test_it_recovers_from_a_60_degree_tilt():
    s, p, fc = start(quat=q.quat_from_euler(np.radians(60), 0.0, 0.0))
    fly(s, p, fc, np.zeros(3), 1.0)
    assert s.tilt_deg < 3.0 and np.linalg.norm(s.rates) < 0.5


def test_it_accelerates_where_asked_and_turns():
    s, p, fc = start()
    fly(s, p, fc, np.array([4.0, 0.0, 0.0]), 2.0, yaw_rate=1.0)
    assert 6.0 < s.vel[0] < 8.5 and abs(s.vel[2]) < 0.5         # ~4 m/s^2 for 2 s, height held
    assert s.rates[2] > 0.8                                      # turning at about the yaw rate asked


def test_with_two_props_gone_the_classic_controller_cannot_fly():
    """The standard controller knows nothing of damage: with two opposite motors dead it loses control.
    This is what the body brain has to learn to do better (spinning hover)."""
    p = q.QuadParams(health=(1.0, 0.0, 1.0, 0.0))
    s = q.QuadState(pos=np.array([0.0, 0.0, 20.0]))
    s.rotor = np.sqrt(q.hover_command(p))
    fc = FlightController(q.QuadParams())
    fly(s, p, fc, np.zeros(3), 2.0)
    assert s.pos[2] < 15.0 or s.tilt_deg > 45.0
