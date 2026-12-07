import numpy as np

from agentic6g.metrics import mean_ci95, recovery_time_s, summarize


def test_mean_ci95_known():
    m, h = mean_ci95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0
    assert abs(h - 2.7764451 * np.sqrt(2.5) / np.sqrt(5)) < 1e-6
    assert np.isnan(mean_ci95([1.0])[1]) and np.isnan(mean_ci95([np.nan])[0])


def test_recovery_time():
    v = np.r_[np.zeros(20), np.full(15, 0.5), np.zeros(30)]
    assert abs(recovery_time_s(v, 20, 0.1) - 1.5) < 1e-9  # first all-zero window starts at 35
    assert np.isnan(recovery_time_s(np.r_[np.zeros(20), np.full(40, 0.5)], 20, 0.1))


def test_summarize_synthetic():
    T = 60
    ep = {"utility": np.ones(T), "viol": np.tile([0.1, 0.2, 0.3], (T, 1)), "power_w": np.full(T, 20.0),
          "thr_E_mbps": np.full(T, 50.0), "energy_eff_mbpj": np.full(T, 4.0),
          "latency_s": np.full(T, 1e-3), "changed": np.arange(T) >= 30, "plan_idx": np.zeros(T, int)}
    s = summarize(ep)
    assert s["utility_post"] == 1.0 and abs(s["viol_embb"] - 0.2) < 1e-12 and s["miss_rate"] == 0
    assert s["recovery_s"] == 0.0
