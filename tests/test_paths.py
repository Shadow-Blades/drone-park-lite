"""Drawn paths (DECISIONS 36): the curve flown is the curve drawn, the follower flies it, a path keeps its world."""
import numpy as np

from sim import paths as pth
from sim import quad as qd
from sim.doodle import DoodlePilot, SpeedPlan, fit
from sim.paths import Path3D, catmull_rom, check_path
from sim.quad_flight import FlightConfig, QuadFlightEnv
from sim.world3d import World3D


def test_the_curve_passes_through_every_point_like_the_viewers():
    P = np.array([[0, 0, 2], [5, 1, 3], [9, -2, 2.5], [14, 0, 4.0]])
    dense, seg = catmull_rom(P)
    assert len(dense) == 3 * 20 + 1 and seg.max() == 2
    assert np.allclose(dense[::20], P)                    # through each point the user placed
    # three.js, centripetal, middle of the middle stretch (computed by hand from CatmullRomCurve3's formulas)
    p0, p1, p2, p3 = P
    d = lambda a, b: float(np.sum((a - b) ** 2)) ** 0.25
    dt0, dt1, dt2 = d(p0, p1), d(p1, p2), d(p2, p3)
    t1 = ((p1 - p0) / dt0 - (p2 - p0) / (dt0 + dt1) + (p2 - p1) / dt1) * dt1
    t2 = ((p2 - p1) / dt1 - (p3 - p1) / (dt1 + dt2) + (p3 - p2) / dt2) * dt1
    w = 0.5
    want = p1 + t1 * w + (-3 * p1 + 3 * p2 - 2 * t1 - t2) * w * w + (2 * p1 - 2 * p2 + t1 + t2) * w ** 3
    assert np.allclose(dense[30], want)


def test_where_it_is_along_the_path():
    P = Path3D([[0, 0, 2], [10, 0, 2], [20, 0, 2]], hover_s=[0, 3, 0], speed=[2, 4, 4])
    assert abs(P.length - 20) < 1e-6
    s, d, q = P.project([6, 1.5, 2])
    assert abs(s - 6) < 0.05 and abs(d - 1.5) < 0.05
    assert abs(P.time_estimate() - (10 / 2 + 10 / 4 + 3)) < 0.05


def test_the_follower_flies_a_drawn_path_and_hovers_where_asked():
    env = QuadFlightEnv(FlightConfig(), worlds=("fpv_park",))
    env.reset(seed=2, options={"world": "fpv_park", "start": [0.0, 0.0, 2.0]})
    env.world = World3D(ceiling=20, bounds=[-50, -50, 50, 50])
    wd = env.wind
    wd.mean[:], wd.gust[:], wd.turb[:], wd.gust_sd, wd.turb_sd = 0.0, 0.0, 0.0, 0.0, 0.0
    spec = {
        "name": "open sky hover",
        "world": "fpv_park",
        "seed": 2,
        "points": [
            {"x": 0, "y": 0, "z": 2, "speed": 3, "hover_s": 0},
            {"x": 8, "y": 0, "z": 3, "speed": 3, "hover_s": 2},
            {"x": 12, "y": 5, "z": 5, "speed": 4, "hover_s": 0},
            {"x": 18, "y": 3, "z": 2.5, "speed": 4, "hover_s": 0},
        ],
    }
    F = fit(env.world, spec)
    plan = SpeedPlan(F)
    pilot = DoodlePilot(plan)
    env.state.pos[:] = plan.P[0]
    env.sensors.update(0.0, env.world, env.state.pos, env.state.R())
    P = Path3D.from_spec(spec)
    off, near_hover = [], 0
    for _ in range(int(40 / env.cfg.dt)):
        *_, term, trunc, info = env.step(pilot(env))
        assert not term, info["crash"]
        off.append(float(np.min(np.linalg.norm(plan.P - env.state.pos, axis=1))))
        near_hover += np.linalg.norm(env.state.pos - P.ctrl[1]) < 0.5
        if pilot.finished and env.t >= pilot.hold_until and env.state.vel @ env.state.vel < 0.25:
            break
    assert pilot.finished and np.mean(off) < 0.35 and max(off) < 1.0
    assert near_hover * env.cfg.dt >= 2.0                 # it held the hover point for its 2 s


def test_saved_paths_load_back(tmp_path, monkeypatch):
    monkeypatch.setattr(pth, "PATHS", tmp_path)
    spec = {"name": "through the pines!", "world": "pine_forest", "seed": 1234,
            "points": [{"x": 1, "y": 2, "z": 3}, {"x": 4, "y": 5, "z": 6, "hover_s": 2, "speed": 5}]}
    f = pth.save_path(spec)
    assert f.name == "through the pines_.json"
    back = pth.load_path("pine_forest", "through the pines_")
    assert back["seed"] == 1234 and back["points"][1]["hover_s"] == 2 and back["points"][0]["speed"] == 3.0
    assert [p["name"] for p in pth.list_paths("pine_forest")] == ["through the pines_"]


def test_a_path_is_flown_in_the_world_it_was_drawn_in():
    env = QuadFlightEnv(FlightConfig(), worlds=("fpv_park",))
    env.reset(seed=777, options={"world": "fpv_park"})
    boxes = env.world.boxes.copy()
    env.reset(seed=777, options={"world": "fpv_park", "start": [1.0, 1.0, 1.5]})
    assert np.array_equal(env.world.boxes, boxes)
    assert np.allclose(env.state.pos, [1.0, 1.0, 1.5])


def test_a_line_through_a_trunk_is_flagged():
    w = World3D(trees=[[5.0, 0.0, 0.3, 10.0]], ceiling=20, bounds=[-50, -50, 50, 50])
    spec = {"points": [{"x": 0, "y": 0, "z": 2}, {"x": 10, "y": 0, "z": 2}]}
    warn = check_path(w, spec)
    assert any("between points 1 and 2" in x for x in warn)
    assert not check_path(w, {"points": [{"x": 0, "y": 3, "z": 2}, {"x": 10, "y": 3, "z": 2}]})
