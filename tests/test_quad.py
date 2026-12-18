"""Quadrotor 6-DoF rigid-body physics and motor dynamics."""
import numpy as np

from sim import quad as q


def flying(p=None, **kw):
    p = p or q.QuadParams()
    s = q.QuadState(pos=np.array([0.0, 0.0, 20.0]), **kw)
    s.rotor = np.sqrt(q.hover_command(p))                 # already spun up to hover
    return s, p


def run(s, p, cmd, seconds, dt=0.002):
    for _ in range(int(round(seconds / dt))):
        q.step(s, cmd, dt, p)
    return s


def test_hover_command_holds_still():
    s, p = flying()
    run(s, p, q.hover_command(p), 2.0)
    assert np.linalg.norm(s.vel) < 0.05 and abs(s.pos[2] - 20.0) < 0.05 and s.tilt_deg < 0.5


def test_full_throttle_climbs_at_about_5_g():
    s, p = flying()
    run(s, p, np.ones(4), 0.3)
    a = (4 * p.max_thrust - p.hover_thrust) / p.mass
    assert 0.6 * a * 0.3 < s.vel[2] < a * 0.3 and s.tilt_deg < 0.5


def test_two_motors_off_on_one_side_flips_it_running_side_up():
    s, p = flying()
    c = q.hover_command(p) * 2
    c[[1, 2]] = 0.0                                       # right-hand motors stop
    run(s, p, c, 0.10)
    assert s.R()[2, 1] > 0.5                              # the body's left side points up: the running side rises
    assert s.rates[0] > 15.0                              # rolling hard (it is upside down 60 ms later)


def test_yaw_comes_from_propeller_drag():
    s, p = flying()
    h = q.hover_command(p)
    run(s, p, h * np.array([1.2, 0.8, 1.2, 0.8]), 0.5)   # clockwise props faster
    assert s.rates[2] > 1.0 and s.tilt_deg < 2.0          # turns anticlockwise, stays level


def test_two_opposite_motors_left_it_can_hold_up_by_spinning():
    """Mueller and D'Andrea's 'relaxed hover': with only two diagonal props it spins about its up axis but stays
    level and in the air when they share the weight equally."""
    base = q.QuadParams()
    p = q.QuadParams(health=(1.0, 0.0, 1.0, 0.0))
    s, _ = flying(p)
    c = np.zeros(4)
    c[[0, 2]] = base.hover_thrust / (2 * p.max_thrust)
    s.rotor = np.sqrt(c)
    run(s, p, c, 3.0)
    assert s.rates[2] > 15.0                              # spinning fast
    assert s.tilt_deg < 5.0 and abs(s.vel[2]) < 0.5       # but upright and holding its height


def test_top_speed_is_like_a_guarded_5_inch_quad():
    s, p = flying()
    tilt = np.radians(78)
    s.quat = q.quat_from_euler(0.0, tilt, 0.0)            # nose down 78 degrees, held there (thrust holds height)
    for _ in range(4000):                                 # 8 s
        q.step(s, np.full(4, (p.hover_thrust / np.cos(tilt)) / (4 * p.max_thrust) * 1.0), 0.002, p)
        s.rates[:] = 0.0                                  # hold the attitude (a perfect controller)
    kmh = np.linalg.norm(s.vel[:2]) * 3.6
    assert 100 < kmh < 170
