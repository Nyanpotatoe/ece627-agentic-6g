import numpy as np
import pytest

from agentic6g.config import load_config
from agentic6g.env import EdgeNetEnv
from agentic6g.model import evaluate
from agentic6g.plans import PLANS, STATIC_IDX
from agentic6g.scheduler import split_rbs

CFG = load_config()


def test_split_rbs():
    n = split_rbs(np.array([1.0, 4.0, 9.0]), np.array([1.0, 1.0, 5.0]), 30.0)
    assert abs(n.sum() - 30) < 1e-6 and (n >= np.array([1, 1, 5]) - 1e-9).all()
    n = split_rbs(np.array([1.0, 1.0]), np.array([20.0, 20.0]), 10.0)  # infeasible: scaled down
    assert abs(n.sum() - 10) < 1e-6


def test_evaluate_budgets_deterministic():
    s = EdgeNetEnv(CFG, seed=1)._state()
    for i in (0, STATIC_IDX, 45, 89):
        m, m2 = evaluate(s, PLANS[i], CFG), evaluate(s, PLANS[i], CFG)
        assert np.array_equal(m["n_rb"], m2["n_rb"]) and m["viol"].tolist() == m2["viol"].tolist()
        for k in range(3):
            assert m["n_rb"][s["slice"] == k].sum() <= PLANS[i]["beta"][k] * s["n_rb_avail"] + 1e-6
        assert m["power_w"] <= CFG["radio"]["p_max_w"] + 1e-9


def test_more_embb_rbs_not_worse():
    s = EdgeNetEnv(CFG, seed=2)._state()
    lo = dict(PLANS[STATIC_IDX], beta=np.array([0.10, 0.70, 0.20]))
    hi = dict(PLANS[STATIC_IDX], beta=np.array([0.10, 0.85, 0.05]))
    assert evaluate(s, hi, CFG)["thr_E_mbps"] >= evaluate(s, lo, CFG)["thr_E_mbps"] - 1e-9


@pytest.mark.parametrize("change", [None, "tighter_sla", "traffic_surge", "new_intent",
                                    {"name": "link_failure", "rb_loss": 0.2, "edge_db": 6}])
def test_env_runs_and_reproduces(change):
    def run(seed):
        env, out = EdgeNetEnv(CFG, "high", change, seed=seed), []
        done = False
        while not done:
            obs, rew, done, info = env.step(STATIC_IDX)
            assert np.isfinite(obs["vec"]).all() and np.isfinite(rew)
            out.append(rew)
        assert len(out) == 200
        return out
    assert run(3) == run(3)
