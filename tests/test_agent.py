import time

import numpy as np
import pytest

from agentic6g.config import load_config
from agentic6g.controllers.agentic import AgenticController
from agentic6g.controllers.agentic import safety
from agentic6g.controllers.agentic.memory import Memory
from agentic6g.env import EdgeNetEnv
from agentic6g.plans import PLANS


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_memory_knn():
    m = Memory(k=2)
    for i, c in enumerate([0.0, 1.0, 10.0, 11.0]):
        m.add([c, c], i, float(i), 0.0)
    assert {p for p, _, _ in m.query([10.4, 10.4])} == {2, 3}


def test_safety_rejects_low_urllc(cfg):
    env = EdgeNetEnv(cfg, "nominal", None, seed=0)
    st = env.reset()["state"]
    bad = {"beta": np.array([0.0, 0.95, 0.05]), "p_frac": 1.0, "f_split": PLANS[0]["f_split"]}
    assert not safety.safe(bad, st, cfg, 0.1)


@pytest.mark.parametrize("change", [None, "tighter_sla", "traffic_surge", "new_intent", "link_failure"])
def test_episode_valid_and_fast(cfg, change):
    env, ag = EdgeNetEnv(cfg, "nominal", change, seed=1), AgenticController(cfg)
    obs, done, lat = env.reset(), False, []
    ag.reset()
    for _ in range(200):
        t = time.perf_counter()
        a = ag.act(obs)
        lat.append(time.perf_counter() - t)
        assert 0 <= a < len(PLANS)
        obs, r, done, info = env.step(a)
        ag.observe(obs, a, r, info)
        if done:
            break
    assert np.mean(lat) < 0.1


def test_reflection_margin(cfg):
    ag = AgenticController(cfg)
    env = EdgeNetEnv(cfg, "nominal", None, seed=2)
    obs = env.reset()
    a = ag.act(obs)
    _, r, _, info = env.step(a)
    bad = dict(info, viol=np.ones(3))
    m0 = ag.margin
    ag.observe(obs, a, r, bad)
    assert ag.margin > m0
    ag.last = (ag.last[0], a, 1.0)  # predicted viol high -> realized not worse
    ag.observe(obs, a, r, dict(info, viol=np.zeros(3)))
    assert ag.margin < m0 + ag.step
