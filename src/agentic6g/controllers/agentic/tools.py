"""Planning tools: what-if twin, arrival forecast, per-slice minimum resource."""
import numpy as np

from ... import model
from ...plans import PLANS


def perturb(state, cfg, mismatch):
    """Return a copy of state with noisy CSI and/or a wrong path-loss exponent applied to the gains."""
    s = dict(state)
    g = np.asarray(state["gain"], float)
    if mismatch:
        if "pathloss_exp_err" in mismatch:  # invert gain to distance with the default exponent, then redo it
            n = cfg["radio"]["pathloss_exp"]
            g = g ** ((n + mismatch["pathloss_exp_err"]) / n)
        if "csi_noise_db" in mismatch:  # fixed seed: every plan sees the same noisy channel
            g = g * 10 ** (np.random.default_rng(0).normal(0, mismatch["csi_noise_db"], g.shape) / 10)
    s["gain"] = g
    return s


def what_if(state, plan_idx, cfg, mismatch=None):
    """Predict the metrics of a plan on a (forecast) state, optionally with a mismatched twin."""
    return model.evaluate(perturb(state, cfg, mismatch) if mismatch else state, PLANS[plan_idx], cfg)


def forecast(history, alpha=0.3):
    """Next state from a list of past states: EWMA of arrivals, everything else from the latest."""
    s = dict(history[-1])
    a = np.asarray(history[0]["arrival_mbps"], float)
    for h in history[1:]:
        a = alpha * np.asarray(h["arrival_mbps"], float) + (1 - alpha) * a
    s["arrival_mbps"] = a
    return s


def min_resource(state, cfg):
    """Per-slice minimum RB fraction: URLLC one RB per user, eMBB/mMTC enough RBs for their rate SLA."""
    r, sla = cfg["radio"], cfg["sla"]
    n_av = max(int(state["n_rb_avail"]), 1)
    sl, g = np.asarray(state["slice"]), np.asarray(state["gain"], float)
    snr = r["p_max_w"] / n_av * g / (10 ** (r["noise_dbm_hz"] / 10) * 1e-3 * r["rb_bw_hz"])
    per_rb = r["rb_bw_hz"] * np.log2(1 + snr) / 1e6  # Mbps per RB at full power
    need = np.ones(len(g))
    tgt = {1: sla["embb_rate_mbps"], 2: sla["mmtc_rate_mbps"]}
    for s, t in tgt.items():
        need = np.where(sl == s, np.ceil(t / np.maximum(per_rb, 1e-9)), need)
    return np.array([need[sl == s].sum() for s in range(3)]) / n_av


def tight_viol(m, state, margin, sla=None):
    """Per-slice violation fraction under a margin-tightened SLA test (SNR +10*margin dB, delay/rate by margin)."""
    sla, sl = sla or state["sla"], np.asarray(state["slice"])
    r, d, snr = np.asarray(m["rate_mbps"]), np.asarray(m["delay_ms"]), np.asarray(m["snr_db"])
    uv = np.where(sl == 0, (d > sla["urllc_delay_ms"] * (1 - margin)) | (snr < sla["urllc_snr_db"] + 10 * margin),
                  np.where(sl == 1, r < sla["embb_rate_mbps"] * (1 + margin), r < sla["mmtc_rate_mbps"] * (1 + margin)))
    return np.array([uv[sl == k].mean() if (sl == k).any() else 0.0 for k in range(3)])
