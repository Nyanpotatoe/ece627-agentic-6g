Agentic Control for 6G Edge Networks
Nick Sydorenko, Ryan Dandrea
ECE 627 AI-Based Wireless Network Design

Overview
--------
Rule-based and DRL controllers fail when the network changes in ways they weren't
designed or trained for:
  - Traffic surges - a busy area can saturate a fixed bandwidth, limiting throughput
    and increasing latency.
  - Weak or failed links - a degraded link will continue to be used instead of
    adapting, compromising reliability.
  - Priority changes - a new intent or a tighter SLA isn't reflected in a fixed rule
    or in a policy trained on the old reward.

An agent can reason by considering the past (rewards of prior actions in similar
states), present (sensing information about the current state), and future (using
past and present data to make predictions). This project tests that idea.

System model
------------
  - Network - one base station (BS) and a co-located edge server. All UE traffic
    travels UE -> BS -> edge server. There is no cloud tier.
  - Users - 24 UEs: 6 URLLC (vehicles), 8 eMBB (video clients), 10 mMTC (sensors).
  - Decisions - slice shares, transmit power and edge CPU shares.
  - Objective - the operator's intent as one weighted sum:
        maximize  w_thr * eMBB throughput - w_energy * P/P_max - w_sla * violations
        violations = 2*viol_U + viol_E + 0.5*viol_M

Controllers
-----------
The controller runs on two timescales:
  - Slow loop (every 100 ms) - picks one of 90 candidate plans (slice shares, power,
    CPU split).
  - Fast loop (every 1 ms TTI) - a price-based scheduler splits each slice's resource
    blocks: n_u = max(n_u_min, sqrt(a_u / lambda)). This keeps the agent's slower
    reasoning out of the per-packet loop.

All three controllers choose from the same 90 plans:
  - static - fixed shares (10% URLLC, 85% eMBB, 5% mMTC), full power.
  - ppo - Stable-Baselines3 PPO, 120k steps on normal traffic only. It can also be
    fine-tuned after a change for comparison.
  - agentic - perceive, remember (k-NN memory of past states, actions and results),
    plan with tools (what-if model, traffic forecast, minimum-resource solver), safety
    check, act, and reflect (a margin that tightens the predicted SLA test).

An optional LLM planner picks from plans the tools already verified (JSON output,
guardrail backup). It's off by default for reproducibility.

Experiments
-----------
  - H1 - 2 loads x 4 unseen changes (tighter SLA, traffic surge, new intent, link
    failure) x 20 seeds.
  - H2 - link failure sweep: 5/10/20% of resource blocks lost, with and without 6 dB
    extra loss at the cell edge.
  - Ablation - full agent vs. no memory vs. no reflection, with an exact and a
    mismatched what-if model.
  - Model mismatch - noisy CSI (0/2/4 dB) and a wrong path-loss exponent (0.3).
  - Fine-tuning - PPO vs. PPO fine-tuned after the change vs. the agent.
  - Decision latency - time from observation to action, vs. the 1 ms and 100 ms
    deadlines.

Install
-------
Requires Python 3.10 or newer.
    pip install -e ".[dev]"

Quick test (a few minutes)
--------------------------
    python scripts/smoke.py
Runs the unit and integration tests, then a short H1 experiment into results/smoke.
Each stage prints [PASS], and the script exits with code 0 on success.
Tests only:
    python -m pytest -q tests

Reproducing the results
-----------------------
All parameters are in configs/default.yaml. Seeds are fixed: training uses seed 0 and
evaluation uses seeds 100 and up. Run from the repository root:

    python experiments/run.py --suite all --seeds 20
    python experiments/plots.py

  - First run - trains the base PPO (about 3 minutes) and warms up the agent memory
    (about 4 minutes) if models/ppo_seed0.zip or models/agent_memory.npz is missing.
  - Resuming - finished episodes are saved in results/ckpt/*.jsonl and skipped on a
    rerun, so the run can continue if the computer sleeps. Progress and an ETA are
    written to results/progress.txt.
  - Runtime - roughly 1 to 2 hours on a multi-core workstation (depends on the
    machine).
  - Options - --fresh discards checkpoints, --quick does a short run, --out DIR writes
    somewhere else.
  - One suite only:
        python experiments/run.py --suite {h1|h2|latency|ablation|mismatch|finetune} --seeds 20

Outputs (results/)
------------------
    h1.csv         3 controllers x 2 loads x 4 changes x 20 seeds
    h2.csv         link failure sweep, plus the best fixed plan in hindsight
    latency.csv    decision latency per step
    ablation.csv   full / no memory / no reflection, exact and mismatched model
    mismatch.csv   agent under CSI noise {0,2,4} dB x path-loss error {0,0.3}
    finetune.csv   PPO, fine-tuned PPO and agent, with fine-tuning wall time
    figs/fig1_utility_vs_decision.png   utility per decision around the change
    figs/fig2_h2_rb_loss.png            link failure sweep
    figs/fig3_metrics_bars.png          main metrics with 95% CIs
    figs/fig4_learning_curves.png       PPO training and agent warm-up
    figs/fig5_ablation_mismatch.png     ablation and mismatch
    figs/fig6_finetune.png              PPO vs. fine-tuned PPO vs. agent, retraining cost
    figs/fig7_latency_cdf.png           decision latency CDF

Configuration
-------------
configs/default.yaml is the only config file (radio, edge, SLA, traffic, timing,
intents, changes, PPO, agent). Load it in Python with
agentic6g.config.load_config(path=None, **overrides).

Optional LLM planner
--------------------
It works with any chat-completions-style HTTP endpoint and needs no extra packages.
To turn it on, set these under agent in configs/default.yaml:
    use_llm: true
    llm_url: <the endpoint URL>
    llm_model: <the model name>
Then set the API key before running:
    set LLM_API_KEY=...        (Windows cmd)
    export LLM_API_KEY=...     (bash)
  - The agent sends the top 5 safe plans to the LLM and asks it to choose one.
  - An invalid answer, a timeout or any API error falls back to the tool-ranked best
    plan.
  - The reported results don't use the LLM planner.

Repository layout
-----------------
configs/default.yaml                     all parameters
src/agentic6g/model.py                   physics model of one decision interval
src/agentic6g/scheduler.py               price-based RB split (fast loop)
src/agentic6g/plans.py                   90-plan action space and utility
src/agentic6g/env.py, gym_env.py         simulator and Gymnasium wrapper
src/agentic6g/controllers/static.py      static baseline
src/agentic6g/controllers/ppo.py         PPO training, fine-tuning and inference
src/agentic6g/controllers/agentic/       agent.py (workflow), memory.py, tools.py, safety.py, llm.py
src/agentic6g/metrics.py                 episode runner, recovery time, 95% CIs
src/agentic6g/games.py                   game theory for the slice-level RB split
experiments/run.py                       experiment suites (resumable)
experiments/plots.py                     figures
scripts/smoke.py                         quick test
tests/                                   unit and integration tests
models/                                  trained PPO and agent memory (generated)
results/                                 CSVs, figures, logs (generated)
