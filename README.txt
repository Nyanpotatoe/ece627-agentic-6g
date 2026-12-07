AGENTIC CONTROL FOR 6G EDGE NETWORKS (ECE 627 project)
=======================================================

What it is
----------
A simulator of one base station and one edge server serving 24 users (6 URLLC,
8 eMBB, 10 mMTC), and three controllers that pick slice shares, transmit power and
edge-CPU shares every 100 ms:
  - static   : fixed split (10% / 85% / 5%), full power
  - ppo      : Stable-Baselines3 PPO trained on normal traffic (optionally fine-tuned after a change)
  - agentic  : perceive, remember (k-NN memory), plan with a what-if model, safety check,
               act, reflect (a margin that tightens the predicted SLA test)
All three choose from the same 90 candidate plans. A price-based scheduler (fast loop)
splits the RBs of each slice. The experiments test four unseen changes (tighter SLA,
traffic surge, new intent, link failure) at two loads, with ablations (no memory, no
reflection), model-mismatch tests (noisy CSI, wrong path-loss exponent), and a
fine-tuned-PPO comparison. The final report is in
Homeworks/Solutions/Final_Report/ECE627_Final_Report.pdf (local copy).

Install
-------
Python 3.10 or newer.
    pip install -e ".[dev]"
For the optional LLM planner also: pip install -e ".[llm]"

Quick test (a few minutes)
--------------------------
    python scripts/smoke.py
Runs the unit and integration tests, then a short h1 experiment into results/smoke.
It prints [PASS] for each stage and exits with code 0 on success.
Tests only: python -m pytest -q tests

Reproduce all results and figures
---------------------------------
All parameters are in configs/default.yaml. Seeds are fixed (evaluation seeds 100 and up,
training seed 0). Run from the repository root:

    python experiments/run.py --suite all --seeds 20
    python experiments/plots.py

The first command trains the base PPO (about 3 minutes) and warms up the agent memory
(about 4 minutes) if models/ppo_seed0.zip and models/agent_memory.npz are missing, then runs
every suite. It is resumable: finished episodes are checkpointed in results/ckpt/*.jsonl and
skipped on a rerun; progress is written to results/progress.txt. The complete run
takes on the order of 1 to 2 hours on a multi-core workstation (rough estimate, depends on
the machine). Use --fresh to discard checkpoints, --quick for a short smoke run, and
--out DIR to write elsewhere. A single suite can be run with
    python experiments/run.py --suite {h1|h2|latency|ablation|mismatch|finetune} --seeds 20

Outputs (results/):
    h1.csv         3 controllers x 2 loads x 4 changes x 20 seeds
    h2.csv         link failure sweep (RB loss 5/10/20%, edge loss 0/6 dB) + best fixed plan
    latency.csv    decision latency per step
    ablation.csv   full / no memory / no reflection, exact twin and under mismatch
    mismatch.csv   agent under CSI noise {0,2,4} dB x path-loss error {0,0.3}
    finetune.csv   PPO, PPO fine-tuned after the change, agentic (with fine-tuning wall time)
    figs/fig1_utility_vs_decision.png   utility per decision around the change
    figs/fig2_h2_rb_loss.png            link-failure sweep
    figs/fig3_metrics_bars.png          headline metrics with 95% CIs
    figs/fig4_learning_curves.png       PPO training and agent warm-up
    figs/fig5_ablation_mismatch.png     ablation and mismatch bars
    figs/fig6_finetune.png              PPO vs fine-tuned PPO vs agent, retraining cost
    figs/fig7_latency_cdf.png           decision latency CDF

Rebuild the report (needs python-docx, docx2pdf and Microsoft Word on Windows):
    python Homeworks/Solutions/Final_Report/make_arch.py   (run inside that folder)
    python Homeworks/Solutions/Final_Report/build_report.py
All report numbers are computed from the results/*.csv files.

Configuration
-------------
configs/default.yaml is the single configuration file (radio, edge, SLA, traffic, timing,
intents, changes, PPO, agent). Load it with agentic6g.config.load_config(path=None, **overrides).

Optional LLM planner
--------------------
Off by default (reproducibility, cost, latency). To enable: set in configs/default.yaml
    agent:
      use_llm: true
      llm_model: claude-sonnet-5-5
and export an API key before running:
    set ANTHROPIC_API_KEY=...        (Windows cmd)
    export ANTHROPIC_API_KEY=...     (bash)
The agent then asks the Anthropic Messages API to choose among the top 5 plans that its tools
already verified as safe. An invalid answer, a timeout or any API error falls back to the
tool-ranked best plan. The reported results do not use the LLM planner.

Repository layout
-----------------
configs/default.yaml                     all parameters
src/agentic6g/model.py                   pure physics/evaluation of one decision interval
src/agentic6g/scheduler.py               price-based RB split (fast loop)
src/agentic6g/plans.py                   90-plan action space and utility
src/agentic6g/env.py, gym_env.py         simulator and Gymnasium wrapper
src/agentic6g/controllers/static.py      static baseline
src/agentic6g/controllers/ppo.py         PPO train / fine-tune / act
src/agentic6g/controllers/agentic/       agent.py (workflow), memory.py, tools.py, safety.py, llm.py
src/agentic6g/metrics.py                 episode runner, recovery time, 95% CI
src/agentic6g/games.py                   game-theory helpers from the slice-level RB game
experiments/run.py                       experiment suites (resumable)
experiments/plots.py                     figures
scripts/smoke.py                         quick check
tests/                                   unit and integration tests
models/                                  trained PPO and agent memory (generated)
results/                                 CSVs, figures, logs (generated)
