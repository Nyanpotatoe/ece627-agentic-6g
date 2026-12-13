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


def test_reflection_margin_and_tightened_scoring(cfg):
    from agentic6g.controllers.agentic import tools
    env = EdgeNetEnv(cfg, "nominal", None, seed=0)
    obs = env.reset()
    c = AgenticController(cfg)
    c.act(obs)
    m0 = c.margin
    ctx, best, _ = c.last
    c.last = (ctx, best, 0.0)  # optimistic prediction
    _, r, _, info = env.step(best)
    info = dict(info, viol=np.ones(3))  # realized violations far above the prediction
    c.observe(obs, best, r, info)
    assert c.margin > m0
    m = tools.what_if(tools.forecast([obs["state"]]), best, cfg)
    st = obs["state"]
    assert tools.tight_viol(m, st, 0.0).sum() == pytest.approx(m["viol"].sum())
    assert tools.tight_viol(m, st, 0.5).sum() > m["viol"].sum()


def test_llm_planner_guardrail(cfg, monkeypatch):
    import io
    import json
    from agentic6g.controllers.agentic import llm

    c = {**cfg, "agent": {**cfg["agent"], "llm_url": "http://x", "llm_model": "m"}}
    cands = [{"plan_idx": 3}, {"plan_idx": 7}]
    reply = lambda t: io.BytesIO(json.dumps({"choices": [{"message": {"content": t}}]}).encode())
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: reply('ok {"plan_idx": 7, "reason": "r"}'))
    assert llm.choose({}, cands, c) == 7
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: reply('{"plan_idx": 99}'))
    assert llm.choose({}, cands, c) is None  # not a verified candidate
    assert llm.choose({}, cands, cfg) is None  # empty URL -> error -> fallback
