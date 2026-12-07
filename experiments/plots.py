"""Figures from results/*.csv and h1_series.npz: python experiments/plots.py [--out results/]."""
import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agentic6g.metrics import mean_ci95

COL = {"static": "tab:gray", "ppo": "tab:blue", "ppo_ft": "tab:cyan", "agentic": "tab:orange",
       "agentic_nomem": "tab:red", "agentic_norefl": "tab:purple", "agentic_mismatch": "tab:orange",
       "best_fixed": "k"}
CHANGES = ["tighter_sla", "traffic_surge", "new_intent", "link_failure"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(out, name):
    """CSV rows as dicts with numeric fields converted (None if file is missing)."""
    p = Path(out) / f"{name}.csv"
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def vals(rows, key, **where):
    return [r[key] for r in rows if all(r.get(k) == v for k, v in where.items())]


def save(fig, out, name):
    Path(out, "figs").mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(Path(out, "figs", name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_utility(out, load_="nominal"):
    """Utility per decision for each change (2x2), mean over seeds."""
    p = Path(out) / "h1_series.npz"
    if not p.exists():
        return
    z = np.load(p)
    fig, axs = plt.subplots(2, 2, figsize=(7, 5))
    for ax, ch in zip(axs.ravel(), CHANGES):
        for c in ("static", "ppo", "agentic"):
            k = f"{load_}__{ch}__{c}"
            if k in z:
                ax.plot(z[k].mean(0), color=COL[c], lw=1.2, label=c.capitalize() if c != "ppo" else "PPO")
                T = z[k].shape[1]
        ax.axvline(T // 2, color="k", ls=":", lw=1)
        ax.set(title=ch.replace("_", " "), xlabel="Decision (100 ms each)", ylabel="Utility")
    axs[0, 0].legend(frameon=False, ncol=3)
    save(fig, out, "fig1_utility_vs_decision")


def fig_h2(out):
    """h2 utility and SLA violation versus RB loss; rows with and without 6 dB edge loss."""
    rows = load(out, "h2")
    if rows is None:
        return
    fig, axs = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
    for r_, db in enumerate((0, 6)):
        for c_, (key, lab) in enumerate((("utility_post", "Post-change utility"), ("viol_post", "Post-change SLA viol."))):
            ax = axs[r_, c_]
            for c in ("static", "ppo", "agentic", "best_fixed"):
                for ld, ls in (("nominal", "-"), ("high", ":")):
                    xs = [0.05, 0.10, 0.20]
                    y = [np.mean(vals(rows, key, controller=c, load=ld, edge_db=float(db), rb_loss=x) or [np.nan]) for x in xs]
                    ax.plot(xs, y, color=COL[c], ls="--" if c == "best_fixed" else ls, marker="o", ms=3,
                            label=f"{c} ({ld})" if r_ == 0 and c_ == 0 else None)
            ax.set(ylabel=lab, title=f"edge loss {db} dB")
            ax.set_xlabel("RB loss" if r_ == 1 else "")
    axs[0, 0].legend(frameon=False, fontsize=6, ncol=2)
    save(fig, out, "fig2_h2_rb_loss")


def bars(ax, rows, key, groups, scale=1.0, **where):
    """One bar per group with 95% CI error bars."""
    m, h = zip(*[mean_ci95([v * scale for v in vals(rows, key, controller=g, **where)]) for g in groups])
    ax.bar(range(len(groups)), m, yerr=np.nan_to_num(h), color=[COL[g] for g in groups], capsize=3)
    ax.set_xticks(range(len(groups)), [g.replace("agentic_", "ag_") for g in groups], rotation=30)


def fig_table(out):
    """Bar charts of the headline metrics with 95% CI."""
    rows = load(out, "h1")
    if rows is None:
        return
    fig, axs = plt.subplots(1, 5, figsize=(13, 3))
    for ax, (k, t, s) in zip(axs, (("utility", "Utility", 1), ("viol", "SLA violations (%)", 100),
                                   ("power_w", "Transmit power (W)", 1), ("ee", "Energy eff. (Mb/J)", 1),
                                   ("recovery_s", "Recovery time (s)", 1))):
        bars(ax, rows, k, ["static", "ppo", "agentic"], s)
        ax.set_title(t)
    save(fig, out, "fig3_metrics_bars")


def fig_learning(out):
    """PPO training reward (SB3 monitor CSV) and agent warm-up utility per episode."""
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for p in glob.glob("models/**/*monitor*.csv", recursive=True)[:1]:
        d = np.genfromtxt(p, delimiter=",", skip_header=2)
        if d.ndim == 2:
            axs[0].plot(np.cumsum(d[:, 1]), d[:, 0], color=COL["ppo"], lw=0.8)
    axs[0].set(title="PPO training", xlabel="Steps", ylabel="Episode reward")
    p = Path("models/agent_warmup.csv")
    if p.exists():
        d = np.genfromtxt(p, delimiter=",", skip_header=1)
        axs[1].plot(d[:, 0], d[:, 1], color=COL["agentic"])
    axs[1].set(title="Agent warm-up", xlabel="Episode", ylabel="Mean utility")
    save(fig, out, "fig4_learning_curves")


def fig_ablation_mismatch(out):
    """Ablation bars (utility, violations) and mismatch bars over CSI noise / path-loss error."""
    ab, mm = load(out, "ablation"), load(out, "mismatch")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    if ab:
        conds = [("exact", {"csi_noise_db": "", "pathloss_exp_err": ""}),
                 ("CSI 2 dB", {"csi_noise_db": 2.0, "pathloss_exp_err": 0.0}),
                 ("CSI 4 dB", {"csi_noise_db": 4.0, "pathloss_exp_err": 0.0}),
                 ("PL err 0.3", {"csi_noise_db": 0.0, "pathloss_exp_err": 0.3})]
        vs = ["agentic", "agentic_nomem", "agentic_norefl"]
        for ax, (k, t, sc) in zip(axs[:2], (("utility", "Utility", 1), ("viol", "SLA violations (%)", 100))):
            for j, v in enumerate(vs):
                m, h = zip(*[mean_ci95([x * sc for x in vals(ab, k, controller=v, **w)]) for _, w in conds])
                ax.bar(np.arange(len(conds)) + 0.27 * (j - 1), m, 0.27, yerr=np.nan_to_num(h), color=COL[v],
                       capsize=2, label=v.replace("agentic_", "ag_"))
            ax.set_xticks(range(len(conds)), [c for c, _ in conds], rotation=20)
            ax.set_title("Ablation: " + t)
        fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.36, 1.08))
    if mm:
        for e, ls in ((0.0, "-"), (0.3, "--")):
            xs = [0.0, 2.0, 4.0]
            ci = [mean_ci95(vals(mm, "utility", csi_noise_db=x, pathloss_exp_err=e)) for x in xs]
            axs[2].errorbar(xs, [c[0] for c in ci], np.nan_to_num([c[1] for c in ci]), color=COL["agentic"], ls=ls,
                            marker="o", capsize=3, label=f"path-loss err {e}")
        axs[2].set(title="Model mismatch", xlabel="CSI noise (dB)", ylabel="Utility")
        axs[2].legend(frameon=False)
    save(fig, out, "fig5_ablation_mismatch")


def fig_finetune(out):
    """PPO vs fine-tuned PPO vs agentic, per change (both loads pooled), with fine-tuning wall time."""
    rows = load(out, "finetune")
    if rows is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    ctrls = ["ppo", "ppo_ft", "agentic"]
    for j, c in enumerate(ctrls):
        m, h = zip(*[mean_ci95(vals(rows, "utility_post", controller=c, change=ch)) for ch in CHANGES])
        axs[0].bar(np.arange(4) + 0.27 * (j - 1), m, 0.27, yerr=np.nan_to_num(h), color=COL[c], capsize=2, label=c)
    axs[0].set_xticks(range(4), [c.replace("_", " ") for c in CHANGES], rotation=20)
    axs[0].set(ylabel="Post-change utility", title="Post-change utility by change")
    axs[0].legend(frameon=False)
    w = [np.mean(vals(rows, "ft_wall_s", controller="ppo_ft", change=ch) or [np.nan]) for ch in CHANGES]
    axs[1].bar(range(4), w, color=COL["ppo_ft"])
    axs[1].set_xticks(range(4), [c.replace("_", " ") for c in CHANGES], rotation=20)
    axs[1].set(ylabel="Fine-tuning wall time (s)", title="Cost of retraining")
    save(fig, out, "fig6_finetune")


def fig_latency(out):
    """Decision-latency CDF (log x) with the 1 ms and 100 ms deadlines."""
    rows = load(out, "latency")
    if rows is None:
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for c in ("static", "ppo", "agentic"):
        x = np.sort(vals(rows, "latency_ms", controller=c))
        if len(x):
            ax.plot(np.maximum(x, 1e-4), np.arange(1, len(x) + 1) / len(x), color=COL[c], label=c)
    for d in (1, 100):
        ax.axvline(d, color="k", ls=":", lw=1)
        ax.text(d, 0.05, f" {d} ms", fontsize=7)
    ax.set(xscale="log", xlabel="Decision latency (ms)", ylabel="CDF")
    ax.legend(frameon=False)
    save(fig, out, "fig7_latency_cdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for f in (fig_utility, fig_h2, fig_table, fig_learning, fig_ablation_mismatch, fig_finetune, fig_latency):
        f(a.out)
    print("figures in", Path(a.out, "figs"))
