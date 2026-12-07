"""Pure physics/evaluation of one decision interval (rate/delay model and fast-loop RB split)."""
import numpy as np

from .scheduler import split_rbs


def evaluate(state, plan, cfg):
    """Metrics for one decision interval given a state dict and a plan (deterministic, no RNG)."""
    r, tr, sla = cfg["radio"], cfg["traffic"], state["sla"]
    W, N0 = r["rb_bw_hz"], 10 ** ((r["noise_dbm_hz"] - 30) / 10)
    dt = cfg["time"]["decision_ms"] / 1e3
    tti = cfg["time"]["tti_ms"] / 1e3
    sl, g, A, Q = state["slice"], state["gain"], state["arrival_mbps"], state["queue_mbit"]
    N = len(sl)
    P = plan["p_frac"] * r["p_max_w"]
    # simplification: one representative TTI per decision: queue seen by a packet = backlog + one TTI of arrivals
    Qe = Q + A * tti
    n, rate, snr, delay = (np.zeros(N) for _ in range(4))
    for k in range(3):
        i = np.where(sl == k)[0]
        B = plan["beta"][k] * state["n_rb_avail"]
        s = plan["beta"][k] * P * g[i] / (B * N0 * W)       # per-RB SNR: slice power split in proportion to RBs
        e = W * np.log2(1 + s) / 1e6                          # Mbps per RB
        L = tr["packet_mbit"][k]
        n_act = max(1, int(np.sum((A[i] > 0) | (Q[i] > 0))))
        f = plan["f_split"][k] * state["edge_cpu_hz"] / n_act  # CPU share per active user
        comp_ms = cfg["edge"]["cycles_per_bit"][k] * L * 1e6 / f * 1e3
        if k == 0:  # C1: min rate so queue + serve + link + compute fits the delay target
            budget_s = max(sla["urllc_delay_ms"] - cfg["edge"]["link_delay_ms"] - comp_ms, 0.05) / 1e3
            r_req = (Qe[i] + L) / budget_s
        else:       # C2 / C3
            r_req = np.full(len(i), sla["embb_rate_mbps"] if k == 1 else sla["mmtc_rate_mbps"])
        a = cfg["scheduler"]["omega"][k] * (A[i] + Q[i] / dt + 1e-3) / np.log2(1 + s)  # a_u = omega L / (W s)
        n[i] = split_rbs(a, r_req / e, B)
        rate[i] = np.maximum(n[i] * e, 1e-9)
        snr[i] = 10 * np.log10(s)
        delay[i] = (Qe[i] + L) / rate[i] * 1e3 + cfg["edge"]["link_delay_ms"] + comp_ms
    uv = np.zeros(N, bool)
    m0, m1, m2 = sl == 0, sl == 1, sl == 2
    uv[m0] = (delay[m0] > sla["urllc_delay_ms"] * (1 + 1e-6)) | (snr[m0] < sla["urllc_snr_db"])
    uv[m1] = rate[m1] < sla["embb_rate_mbps"] * (1 - 1e-6)
    uv[m2] = rate[m2] < sla["mmtc_rate_mbps"] * (1 - 1e-6)  # viol[2] = fraction of mMTC users not served
    served = np.minimum(rate, Q / dt + A)
    thr_E = float(served[m1].sum())
    return {"rate_mbps": rate, "delay_ms": delay, "user_viol": uv, "snr_db": snr,
            "viol": np.array([uv[sl == k].mean() for k in range(3)]),
            "thr_E_mbps": thr_E, "thr_E_norm": thr_E / (m1.sum() * cfg["sla"]["embb_rate_mbps"]),
            "power_w": float(P), "power_frac": float(plan["p_frac"]),
            "energy_eff_mbpj": float(served.sum() / P), "n_rb": n}
