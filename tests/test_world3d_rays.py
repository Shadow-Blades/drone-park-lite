"""The sensor rays test only the (ray, box) pairs that can meet (sim/world3d._ray_aabbs). That made a park flight
step about twice as fast, so the viewer keeps real time; it must not change a single answer."""
import numpy as np

from sim import world3d as w3
from sim.quad_flight import QuadFlightEnv, WORLDS


def _cases(world, n, seed):
    env = QuadFlightEnv(worlds=WORLDS)
    env.reset(seed=3, options={"world": world})
    W = env.world
    if len(W.frames):
        F = W.frames
    else:
        B = W.boxes
        F = np.concatenate([np.stack([B[:, 0], B[:, 1], np.zeros(len(B))], 1), np.stack([B[:, 2], B[:, 3], B[:, 4]], 1)], 1)
    lo, hi, live = F[:, :3], F[:, 3:6], F[:, 5] > F[:, 2]
    rng = np.random.default_rng(seed)
    for k in range(n):
        j = rng.integers(len(F))
        o = rng.uniform(lo[j] - 2, hi[j] + 2)                 # near a structure, sometimes inside it
        K = int(rng.choice([50, 432]))
        D = rng.normal(size=(K, 3))
        if k % 5 == 0:
            D[:, rng.integers(3)] = 0.0                       # rays flat along an axis
        D /= np.maximum(np.linalg.norm(D, axis=1)[:, None], 1e-12)
        O = o + rng.normal(0, 0.05, (K, 3)) if k % 2 else np.broadcast_to(o, (K, 3))
        yield O, D, lo, hi, live


def test_the_quick_ray_test_gives_the_very_same_answers():
    for world, n in (("fpv_park", 60),):
        for O, D, lo, hi, live in _cases(world, n, seed=11):
            assert np.array_equal(w3._ray_aabbs(O, D, lo, hi, live), w3._ray_aabbs_all(O, D, lo, hi, live)), world


def test_a_park_flight_is_the_same_with_the_quick_ray_test(monkeypatch):
    """The same flight, with every pair tested and with the quick test: the same to the last bit."""
    from sim.paths import load_path
    from sim.prepare import prepare
    from sim.execute import Flight
    from sim.restrictions import Restrictions
    spec = load_path("fpv_park", "arch loops")

    def fly():
        env = QuadFlightEnv(worlds=WORLDS)
        env.reset(seed=int(spec["seed"]), options={"world": spec["world"]})
        prep = prepare(env.world, spec, Restrictions.parse({}))
        fl = Flight(env, spec, prep.F, prep.plan)
        out = []
        for _ in range(60):
            fl.step()
            out.append(np.concatenate([env.state.pos, env.state.vel, env.sensors.read["lidar"].ravel()]))
            if fl.over:
                break
        return np.array(out)

    quick = fly()
    monkeypatch.setattr(w3, "_ray_aabbs", w3._ray_aabbs_all)
    every = fly()
    assert quick.shape == every.shape and np.array_equal(quick, every)
