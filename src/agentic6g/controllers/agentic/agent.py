"""AgenticController: perceive, remember, plan with tools, safety check, act, reflect."""
import numpy as np

from ...plans import F_SPLITS, PLANS, utility
from . import llm, safety, tools
from .memory import Memory


def perceive(state, cfg):
    """Context vector: per-slice mean gain dB, arrival, queue, intent weights, RB availability."""
    sl, g = np.asarray(state["slice"]), np.asarray(state["gain"], float)
    f = lambda x, s: float(np.mean(np.asarray(x)[sl == s]))
    it = state["intent"]
    return np.array([10 * np.log10(f(g, s) + 1e-30) for s in range(3)]
                    + [f(state["arrival_mbps"], s) for s in range(3)]
                    + [f(state["queue_mbit"], s) for s in range(3)]
                    + [it["w_thr"], it["w_energy"], it["w_sla"], state["n_rb_avail"] / cfg["radio"]["n_rb"]])


N_F, N_REFINE = len(F_SPLITS), 5


def _viol(m):
    return (2 * m["viol"][0] + m["viol"][1] + 0.5 * m["viol"][2]) / 3.5


class AgenticController:
    def __init__(self, cfg, use_memory=True, use_reflection=True, mismatch=None, memory=None, explore=0.0):
        self.cfg, a = cfg, cfg["agent"]
        self.use_memory, self.use_reflection, self.mismatch, self.explore = use_memory, use_reflection, mismatch, explore
        self.memory = memory if memory is not None else Memory(a["knn_k"])
        self.margin0, self.step = a["margin_init"], a["margin_step"]
        self.name = "agentic"
        self.margin = self.margin0
        self.llm_calls = self.llm_fallbacks = 0
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self):
        """Clear per-episode state; memory and margin persist across episodes."""
        self.hist, self.last = [], None

    def act(self, obs):
        """Pick a plan index for the next decision."""
        cfg, st = self.cfg, obs["state"]
        self.hist = (self.hist + [st])[-5:]
        fs, ctx, intent = tools.forecast(self.hist), perceive(st, self.cfg), st["intent"]
        mr = tools.min_resource(fs, cfg)[0] * (1 + self.margin)  # cheap prune before any what-if
        cand = [i for i, p in enumerate(PLANS) if p["beta"][0] >= mr]
        # shortcut: what-if is ~1.5 ms/plan, so screen one CPU split per (beta, power) group, then
        # refine all CPU splits of the best groups; upgrade to full 90-plan scoring if evaluate gets faster
        ms, score, pv = {}, {}, {}

        def scan(idx):
            for i in idx:
                ms[i] = tools.what_if(fs, i, cfg, self.mismatch)
                score[i], pv[i] = utility(ms[i], intent), _viol(ms[i])

        scan([i for i in cand if i % N_F == 0])
        top = sorted(score, key=lambda i: -score[i])[:N_REFINE]
        scan([j for i in top for j in range(i - i % N_F, i - i % N_F + N_F) if j in cand and j not in ms])
        if self.use_memory and self.memory.n_neighbors() >= 3:
            for p, u, v in self.memory.query(ctx):
                if p in score:
                    score[p] = 0.5 * score[p] + 0.5 * u - max(v - pv[p], 0.0)
        ok = sorted((i for i in ms if safety.safe(i, fs, cfg, self.margin, ms[i])), key=lambda i: -score[i])
        if ok:
            best = ok[0]
        else:  # fallback: most URLLC share, full power
            best = max(range(len(PLANS)), key=lambda i: (PLANS[i]["beta"][0], PLANS[i]["p_frac"]))
            score[best], pv[best] = 0.0, 0.0
        if cfg["agent"].get("use_llm") and ok:
            top = [dict(plan_idx=i, beta=PLANS[i]["beta"].round(3).tolist(), p_frac=PLANS[i]["p_frac"],
                        pred_utility=float(score[i]), pred_viol=float(pv[i]))
                   for i in ok[: cfg["agent"].get("top_k_for_llm", 5)]]
            self.llm_calls += 1
            pick = llm.choose({"context": ctx.round(3).tolist(), "intent": intent}, top, cfg)
            if pick is None:
                self.llm_fallbacks += 1
            else:
                best = pick
        if self.explore and ok and self.rng.random() < self.explore:
            best = int(self.rng.choice(ok))
        self.last = (ctx, best, pv[best])
        return int(best)

    def observe(self, obs, action, reward, info):
        """Store the realized outcome and adapt the safety margin."""
        ctx, _, pred = self.last
        viol = _viol(info)
        self.memory.add(ctx, action, utility(info, self._intent(obs)), viol)
        if self.use_reflection:
            if viol > self.cfg["agent"].get("viol_target", 0.05) and viol > pred:
                self.margin = min(self.margin + self.step, 0.5)
            else:
                self.margin *= 0.98

    def _intent(self, obs):
        return self.hist[-1]["intent"]


def warmup(cfg, episodes=None, **kw):
    """Run a fresh agent on nominal traffic (no change, some exploration) to fill its memory; returns it."""
    from ...env import EdgeNetEnv
    ctrl = AgenticController(cfg, explore=0.2, **kw)
    for ep in range(episodes if episodes is not None else cfg["agent"]["warmup_episodes"]):
        env = EdgeNetEnv(cfg, "nominal", None, seed=10_000 + ep)
        obs, done = env.reset(), False
        ctrl.reset()
        while not done:
            a = ctrl.act(obs)
            obs, r, done, info = env.step(a)
            ctrl.observe(obs, a, r, info)
    ctrl.explore = 0.0
    ctrl.reset()
    return ctrl
