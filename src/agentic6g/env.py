"""EdgeNetEnv: 1 BS + edge server, 24 users, mobile users, fluctuating traffic, mid-episode changes."""
import copy

import numpy as np

from .model import evaluate
from .plans import PLANS, utility

OBS_FIELDS = (["snr_db/30:urllc", "snr_db/30:embb", "snr_db/30:mmtc"]
              + ["log1p_arrival_mbps:urllc", "log1p_arrival_mbps:embb", "log1p_arrival_mbps:mmtc"]
              + ["log1p_queue_mbit:urllc", "log1p_queue_mbit:embb", "log1p_queue_mbit:mmtc"]
              + ["last_viol:urllc", "last_viol:embb", "last_viol:mmtc"]
              + ["last_power_frac", "last_thr_E_norm", "t/T", "w_thr", "w_energy", "w_sla",
                 "n_rb_avail/n_rb", "urllc_delay_ms/1", "embb_rate_mbps/40"])


class EdgeNetEnv:
    """Simulator; step(plan_idx) -> (obs, reward, done, info)."""

    def __init__(self, cfg, load="nominal", change=None, seed=0):
        self.cfg, self.load, self.seed = cfg, load, seed
        self.change = {"name": change} if isinstance(change, str) else change
        u = cfg["users"]
        self.slice = np.array([0] * u["U"] + [1] * u["E"] + [2] * u["M"])
        self.N = len(self.slice)
        self.T = cfg["time"]["decisions_per_episode"]
        self.reset()

    def reset(self, seed=None):
        """Restart the episode (optionally with a new seed) and return the first observation."""
        if seed is not None:
            self.seed = seed
        c, r = self.cfg, self.cfg["radio"]
        self.rng = np.random.default_rng(self.seed)
        rad = r["min_dist_m"] + (r["cell_radius_m"] - r["min_dist_m"]) * np.sqrt(self.rng.random(self.N))
        ang = self.rng.uniform(0, 2 * np.pi, self.N)
        self.pos = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        self.shadow = self.rng.normal(0, r["shadow_sigma_db"], self.N)
        self.ar = self.rng.normal(0, c["traffic"]["ar_sigma"], self.N)
        self.sla = dict(c["sla"])
        self.intent = dict(c["intent"]["default"])
        self.n_rb_avail, self.edge_db, self.surge = r["n_rb"], 0.0, 1.0
        self.queue = np.zeros(self.N)
        self.t = 0
        self.last = {"viol": np.zeros(3), "power_frac": 0.0, "thr_E_norm": 0.0}
        if self.change is not None and c["time"]["change_at"] == 0:
            self._apply_change()
        self._draw_arrivals()
        return self._obs()

    def _gain(self):
        r = self.cfg["radio"]
        d = np.maximum(np.linalg.norm(self.pos, axis=1), r["min_dist_m"])
        pl = r["pathloss_ref_db"] + 10 * r["pathloss_exp"] * np.log10(d) + self.shadow
        pl = pl + self.edge_db * (d > 0.7 * r["cell_radius_m"])
        return 10 ** (-pl / 10)

    def _draw_arrivals(self):
        tr = self.cfg["traffic"]
        mean = np.array(tr["mean_mbps"])[self.slice] * tr["load"][self.load]
        mean = mean * np.where(self.slice < 2, self.surge, 1.0)
        a = mean * np.exp(self.ar - tr["ar_sigma"] ** 2 / 2)
        on = self.rng.random(self.N) < tr["urllc_p_on"]
        self.arrival = np.where(self.slice == 0, a * on / tr["urllc_p_on"], a)

    def _state(self):
        return {"slice": self.slice.copy(), "gain": self._gain(), "arrival_mbps": self.arrival.copy(),
                "queue_mbit": self.queue.copy(), "n_rb_avail": self.n_rb_avail,
                "edge_cpu_hz": self.cfg["edge"]["cpu_hz"], "sla": dict(self.sla), "intent": dict(self.intent)}

    def _obs(self):
        c, r = self.cfg, self.cfg["radio"]
        s = self._state()
        n0w = 10 ** ((r["noise_dbm_hz"] - 30) / 10) * r["rb_bw_hz"]
        snr = 10 * np.log10(r["p_max_w"] * s["gain"] / (self.n_rb_avail * n0w))  # flat full-power PSD
        per = lambda x, f: [f(x[self.slice == k].mean()) for k in range(3)]
        w = self.intent
        vec = np.array(per(snr, lambda v: v / 30) + per(self.arrival, np.log1p) + per(self.queue, np.log1p)
                       + list(self.last["viol"]) + [self.last["power_frac"], self.last["thr_E_norm"], self.t / self.T,
                                                    w["w_thr"], w["w_energy"], w["w_sla"],
                                                    self.n_rb_avail / r["n_rb"], self.sla["urllc_delay_ms"],
                                                    self.sla["embb_rate_mbps"] / 40], np.float32)
        return {"state": s, "vec": vec, "t": self.t}

    def _apply_change(self):
        ch = self.change
        spec = {**self.cfg["changes"][ch["name"]], **{k: v for k, v in ch.items() if k != "name"}}
        if ch["name"] == "tighter_sla":
            self.sla.update(urllc_delay_ms=spec["urllc_delay_ms"], embb_rate_mbps=spec["embb_rate_mbps"])
        elif ch["name"] == "traffic_surge":
            self.surge = spec["factor"]
        elif ch["name"] == "new_intent":
            self.intent = dict(self.cfg["intent"][spec["to"]])
        elif ch["name"] == "link_failure":
            self.n_rb_avail = int(round(self.cfg["radio"]["n_rb"] * (1 - spec["rb_loss"])))
            self.edge_db = spec["edge_db"]

    def step(self, plan_idx):
        """Apply plan for one 100 ms decision; returns (obs, reward, done, info)."""
        c, r = self.cfg, self.cfg["radio"]
        dt = c["time"]["decision_ms"] / 1e3
        m = evaluate(self._state(), PLANS[plan_idx], c)
        reward = utility(m, self.intent)
        info = {**m, "t": self.t, "changed": self.change is not None and self.t >= c["time"]["change_at"],
                "plan_idx": int(plan_idx)}
        self.queue = np.maximum(self.queue + (self.arrival - m["rate_mbps"]) * dt, 0.0)
        self.last = {"viol": m["viol"], "power_frac": m["power_frac"], "thr_E_norm": m["thr_E_norm"]}
        # mobility, slow shadowing, traffic fluctuation
        sp = self.rng.uniform(*r["speed_mps"], self.N) * dt
        th = self.rng.uniform(0, 2 * np.pi, self.N)
        self.pos = self.pos + np.c_[sp * np.cos(th), sp * np.sin(th)]
        d = np.linalg.norm(self.pos, axis=1)
        self.pos *= np.minimum(1, r["cell_radius_m"] / np.maximum(d, 1e-9))[:, None]
        rho = r["shadow_rho"]
        self.shadow = rho * self.shadow + np.sqrt(1 - rho ** 2) * self.rng.normal(0, r["shadow_sigma_db"], self.N)
        rho, sg = c["traffic"]["ar_rho"], c["traffic"]["ar_sigma"]
        self.ar = rho * self.ar + np.sqrt(1 - rho ** 2) * self.rng.normal(0, sg, self.N)
        self.t += 1
        if self.change is not None and self.t == c["time"]["change_at"]:
            self._apply_change()
        self._draw_arrivals()
        return self._obs(), reward, self.t >= self.T, info
