"""Episode runner, recovery time, confidence intervals and per-episode summaries."""
import time

import numpy as np
from scipy import stats

W_SLICE = np.array([2.0, 1.0, 0.5])  # same slice weights as plans.utility
DEADLINE_MS = 100.0


def run_episode(env, controller):
    """Run one episode; returns per-step arrays plus decision latency (s) per step."""
    obs = env.reset()
    controller.reset()
    keys = ("viol", "power_w", "thr_E_mbps", "energy_eff_mbpj")
    ep = {k: [] for k in keys + ("utility", "latency_s", "changed", "plan_idx")}
    done = False
    while not done:
        t0 = time.perf_counter()
        a = controller.act(obs)
        ep["latency_s"].append(time.perf_counter() - t0)
        obs, r, done, info = env.step(a)
        controller.observe(obs, a, r, info)
        ep["utility"].append(float(r))
        ep["changed"].append(bool(info["changed"]))
        ep["plan_idx"].append(int(info["plan_idx"]))
        for k in keys:
            ep[k].append(np.asarray(info[k], dtype=float))
    return {k: np.asarray(v) for k, v in ep.items()}


def recovery_time_s(viol_series, change_at, decision_s):
    """Seconds after the change until the 10-decision rolling violation is <= pre-change mean + 1 pp (NaN if never)."""
    v = np.asarray(viol_series, dtype=float)
    pre = v[:change_at].mean()
    for s in range(change_at, len(v) - 9):  # windows lie fully after the change
        if v[s:s + 10].mean() <= pre + 0.01:
            return (s - change_at) * decision_s
    return float("nan")


def mean_ci95(x):
    """Mean and 95% t-interval half-width, ignoring NaNs (half-width NaN if fewer than 2 values)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(ep, decision_s=0.1):
    """Flat dict of episode metrics (overall, pre/post change, per slice, recovery, latency)."""
    viol = ep["viol"]
    wviol = viol @ W_SLICE / W_SLICE.sum()
    ch = np.flatnonzero(ep["changed"])
    c = int(ch[0]) if len(ch) else None
    series = {"utility": ep["utility"], "viol": wviol, "power_w": ep["power_w"],
              "ee": ep["energy_eff_mbpj"], "thr_E": ep["thr_E_mbps"]}
    out = {}
    for k, s in series.items():
        out[k] = float(np.mean(s))
        out[k + "_pre"] = float(np.mean(s[:c])) if c else float("nan")
        out[k + "_post"] = float(np.mean(s[c:])) if c is not None else float("nan")
    for i, n in enumerate(("urllc", "embb", "mmtc")):
        out["viol_" + n] = float(viol[:, i].mean())
    out["recovery_s"] = recovery_time_s(wviol, c, decision_s) if c else float("nan")
    lat = ep["latency_s"] * 1e3
    out["lat_mean_ms"] = float(lat.mean())
    out["lat_p99_ms"] = float(np.percentile(lat, 99))
    out["miss_rate"] = float((lat > DEADLINE_MS).mean())
    return out
