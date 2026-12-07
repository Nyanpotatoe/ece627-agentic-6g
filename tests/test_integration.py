"""Rough end-to-end checks: every change x controller, determinism, budget invariants."""
import math

import numpy as np
import pytest

from agentic6g.controllers import make_controller
from agentic6g.env import EdgeNetEnv
from agentic6g.plans import PLANS

CHANGES = ["tighter_sla", "traffic_surge", "new_intent", "link_failure"]
CONTROLLERS = ["static", "ppo", "ppo_ft", "agentic", "agentic_nomem",
               "agentic_norefl", "agentic_mismatch"]


@pytest.fixture(scope="module")
def ppo_path(tmp_path_factory):
    """Tiny 256-step PPO model trained once (module P2 API: train(cfg, path))."""
    from agentic6g.config import load_config
    from agentic6g.controllers import ppo
    cfg = load_config()
    cfg["ppo"]["total_steps"] = 256
    path = str(tmp_path_factory.mktemp("ppo") / "model")
    ppo.train(cfg, path)
    return path


def _make(name, cfg, ppo_path):
    kw = {"model_path": ppo_path} if name.startswith("ppo") else {}
    return make_controller(name, cfg, **kw)


def _run(env, ctl, check=None):
    obs, infos = env.reset(), []
    ctl.reset()
    done = False
    while not done:
        a = ctl.act(obs)
        assert 0 <= int(a) < len(PLANS)
        obs, r, done, info = env.step(int(a))
        ctl.observe(obs, a, r, info)
        if check:
            check(info)
        infos.append(info)
    return infos


def _invariants(cfg):
    rd = cfg["radio"]

    def check(info):
        beta = PLANS[info["plan_idx"]]["beta"]
        assert beta.sum() <= 1 + 1e-9
        assert info["power_w"] <= rd["p_max_w"] + 1e-9
        assert np.sum(info["n_rb"]) <= rd["n_rb"] + 1e-6
    return check


@pytest.mark.parametrize("name", CONTROLLERS)
@pytest.mark.parametrize("change", CHANGES)
def test_episode(cfg, ppo_path, name, change):
    env = EdgeNetEnv(cfg, change=change, seed=1)
    infos = _run(env, _make(name, cfg, ppo_path), _invariants(cfg))
    assert len(infos) == cfg["time"]["decisions_per_episode"]
    for i in infos:
        for k in ("thr_E_mbps", "thr_E_norm", "power_w", "energy_eff_mbpj"):
            assert not math.isnan(i[k])
        assert not np.isnan(i["viol"]).any() and not np.isnan(i["delay_ms"]).any()


def test_static_determinism(cfg):
    def series():
        ctl = make_controller("static", cfg)
        return [i["thr_E_norm"] for i in _run(EdgeNetEnv(cfg, seed=3), ctl)]
    assert series() == series()
