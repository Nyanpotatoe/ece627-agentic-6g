"""Experiment runner: python experiments/run.py --suite {h1,h2,latency,ablation,mismatch,finetune,all} [--seeds N] [--quick]."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one torch thread per worker process

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from agentic6g.config import load_config
from agentic6g.env import EdgeNetEnv
from agentic6g.metrics import run_episode, summarize
from agentic6g.plans import PLANS, STATIC_IDX

CHANGES = ["tighter_sla", "traffic_surge", "new_intent", "link_failure"]
LOADS = ["nominal", "high"]
SEED0 = 100  # evaluation seeds start here; training uses other seeds
PPO_PATH, MEM_PATH = "models/ppo_seed0.zip", "models/agent_memory.npz"
AGENTIC = {"agentic": (True, True), "agentic_nomem": (False, True),
           "agentic_norefl": (True, False), "agentic_mismatch": (True, True)}


class FixedController:
    """Always plays one plan index (used for the best-fixed-plan search)."""
    name = "fixed"

    def __init__(self, idx):
        self.idx = idx

    def reset(self):
        pass

    def act(self, obs):
        return self.idx

    def observe(self, *a):
        pass


def get_cfg(quick):
    """Default config; quick mode shortens the episode."""
    cfg = load_config()
    if quick:
        cfg["time"].update(decisions_per_episode=60, change_at=30)
    return cfg


def ensure_models(cfg, quick):
    """Train the base PPO and warm up the agent memory if the files are missing."""
    if not Path(PPO_PATH).exists():
        from agentic6g.controllers.ppo import train_ppo
        print("training base PPO ...", flush=True)
        train_ppo(cfg, PPO_PATH, total_steps=2048 if quick else None)
    if not Path(MEM_PATH).exists():
        from agentic6g.controllers.agentic.agent import AgenticController
        print("warming up agent memory ...", flush=True)
        ctrl, rows = AgenticController(cfg, explore=0.2), []
        for ep in range(cfg["agent"]["warmup_episodes"]):
            env = EdgeNetEnv(cfg, "nominal", None, seed=10_000 + ep)
            obs, done, ctrl_u = env.reset(), False, []
            ctrl.reset()
            while not done:
                a = ctrl.act(obs)
                obs, r, done, info = env.step(a)
                ctrl.observe(obs, a, r, info)
                ctrl_u.append(r)
            rows.append({"episode": ep, "utility": float(np.mean(ctrl_u))})
        os.makedirs("models", exist_ok=True)
        ctrl.memory.save(MEM_PATH)
        write_csv("models/agent_warmup.csv", rows)


def build(name, cfg, kw):
    """Controller by name; agentic variants start from the saved warm-up memory."""
    if name == "fixed":
        return FixedController(kw["idx"])
    if name in AGENTIC:
        from agentic6g.controllers.agentic.agent import AgenticController
        from agentic6g.controllers.agentic.memory import Memory
        mem, refl = AGENTIC[name]
        return AgenticController(cfg, use_memory=mem, use_reflection=refl, mismatch=kw.get("mismatch"),
                                 memory=Memory(cfg["agent"]["knn_k"]).load(MEM_PATH))
    from agentic6g.controllers import make_controller
    return make_controller(name, cfg, **kw)


def worker(job):
    """Run one episode; returns (meta, summary, utility series, latency ms series)."""
    cfg = get_cfg(job["quick"])
    env = EdgeNetEnv(cfg, load=job["load"], change=job["change"], seed=SEED0 + job["seed"])
    ep = run_episode(env, build(job["ctrl"], cfg, job.get("kw", {})))
    return job["meta"], summarize(ep, cfg["time"]["decision_ms"] / 1000), ep["utility"], ep["latency_s"] * 1e3


def jobs_for(quick, seeds, ctrls, cases, **extra):
    """Cross product of cases x controllers x seeds; case = (load, change, meta dict)."""
    out = []
    for load, change, meta in cases:
        for c in ctrls:
            kw, m = ({"model_path": PPO_PATH} if c == "ppo" else {}), meta
            if isinstance(c, tuple):  # (name, kw, extra meta)
                c, kw, m2 = c
                m = {**meta, **m2}
            for s in range(seeds):
                out.append({"quick": quick, "load": load, "change": change, "ctrl": c, "kw": kw, "seed": s,
                            "meta": {**m, "controller": c, "seed": s}, **extra})
    return out


def run_jobs(jobs):
    """Run jobs in a process pool; list of worker results."""
    print(f"  {len(jobs)} episodes", flush=True)
    with ProcessPoolExecutor() as ex:
        return list(ex.map(worker, jobs, chunksize=max(1, len(jobs) // 64)))


def write_csv(path, rows):
    """Write dict rows (union of keys as header)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def rows_of(res):
    return [{**m, **s} for m, s, _, _ in res]


def h1_cases():
    return [(ld, ch, {"load": ld, "change": ch}) for ld in LOADS for ch in CHANGES]


def suite_h1(out, seeds, quick, ctrls=("static", "ppo", "agentic"), name="h1"):
    res = run_jobs(jobs_for(quick, seeds, ctrls, h1_cases()))
    write_csv(f"{out}/{name}.csv", rows_of(res))
    if name == "h1":
        ser = {}
        for m, _, u, _ in res:
            ser.setdefault(f"{m['load']}__{m['change']}__{m['controller']}", []).append(u)
        np.savez(f"{out}/h1_series.npz", **{k: np.array(v) for k, v in ser.items()})


def suite_h2(out, seeds, quick):
    cases = [(ld, {"name": "link_failure", "rb_loss": rl, "edge_db": db},
              {"load": ld, "rb_loss": rl, "edge_db": db, "change": "link_failure"})
             for ld in LOADS for rl in (0.05, 0.10, 0.20) for db in (0, 6)]
    res = run_jobs(jobs_for(quick, seeds, ["static", "ppo", "agentic"], cases))
    rows = rows_of(res)
    fs = min(seeds, 2 if quick else 5)  # fewer seeds for the 90-plan hindsight search
    plans = sorted({*range(0, len(PLANS), 9), STATIC_IDX}) if quick else range(len(PLANS))
    jobs = []
    for ld, ch, m in cases:
        for i in plans:
            jobs += jobs_for(quick, fs, [("fixed", {"idx": i}, {"plan": i})], [(ld, ch, m)])
    fres = run_jobs(jobs)
    best = {}  # case -> plan -> list of (meta, summary)
    for m, s, _, _ in fres:
        best.setdefault((m["load"], m["rb_loss"], m["edge_db"]), {}).setdefault(m["plan"], []).append((m, s))
    for case, byplan in best.items():
        top = max(byplan.values(), key=lambda L: np.mean([s["utility_post"] for _, s in L]))
        rows += [{**m, **s, "controller": "best_fixed"} for m, s in top]
    write_csv(f"{out}/h2.csv", rows)


def suite_latency(out, seeds, quick):
    cases = [("nominal", "tighter_sla", {"load": "nominal", "change": "tighter_sla"})]
    res = run_jobs(jobs_for(quick, seeds, ["static", "ppo", "agentic"], cases))
    write_csv(f"{out}/latency.csv", [{"controller": m["controller"], "seed": m["seed"], "step": t, "latency_ms": l}
                                     for m, _, _, lat in res for t, l in enumerate(lat)])


def suite_ablation(out, seeds, quick):
    suite_h1(out, seeds, quick, ("agentic", "agentic_nomem", "agentic_norefl"), "ablation")


def suite_mismatch(out, seeds, quick):
    ctrls = [("agentic_mismatch", {"mismatch": {"csi_noise_db": n, "pathloss_exp_err": e}},
              {"csi_noise_db": n, "pathloss_exp_err": e}) for n in (0, 2, 4) for e in (0, 0.3)]
    res = run_jobs(jobs_for(quick, seeds, ctrls, h1_cases()))
    write_csv(f"{out}/mismatch.csv", rows_of(res))


def suite_finetune(out, seeds, quick):
    from agentic6g.controllers.ppo import finetune_ppo
    cfg, rows, jobs = get_cfg(quick), [], []
    steps = 512 if quick else None
    for ld in LOADS:
        for ch in CHANGES:
            t0 = time.perf_counter()
            path = finetune_ppo(cfg, PPO_PATH, ch, ld, steps)
            wall = time.perf_counter() - t0
            print(f"  fine-tuned {ld}/{ch} in {wall:.1f} s", flush=True)
            jobs += jobs_for(quick, seeds, ["ppo", ("ppo_ft", {"model_path": path}, {"ft_wall_s": wall}), "agentic"],
                             [(ld, ch, {"load": ld, "change": ch})])
    write_csv(f"{out}/finetune.csv", rows_of(run_jobs(jobs)))


SUITES = {"h1": suite_h1, "h2": suite_h2, "latency": suite_latency, "ablation": suite_ablation,
          "mismatch": suite_mismatch, "finetune": suite_finetune}


def print_table(path):
    """Plain-text mean table per controller."""
    if not Path(path).exists():
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    print(f"\n{path}")
    print(f"{'controller':<18}{'n':>5}{'utility':>9}{'viol%':>8}{'power_W':>9}{'EE':>7}{'recov_s':>9}")
    for c in dict.fromkeys(r["controller"] for r in rows):
        R = [r for r in rows if r["controller"] == c]
        g = lambda k: np.nanmean([float(r[k]) for r in R]) if not all(r[k] in ("", "nan") for r in R) else np.nan
        print(f"{c:<18}{len(R):>5}{g('utility'):>9.3f}{100 * g('viol'):>8.1f}{g('power_w'):>9.1f}{g('ee'):>7.2f}{g('recovery_s'):>9.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=[*SUITES, "all"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    seeds = 2 if a.quick else a.seeds
    Path(a.out).mkdir(exist_ok=True)
    ensure_models(get_cfg(a.quick), a.quick)
    for s in (SUITES if a.suite == "all" else [a.suite]):
        print(f"suite {s}", flush=True)
        SUITES[s](a.out, seeds, a.quick)
    for f in ("h1", "h2", "ablation", "mismatch", "finetune"):
        print_table(f"{a.out}/{f}.csv")
