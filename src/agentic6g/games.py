"""Game-theoretic slice-level RB allocation (Kelly bidding NE; TU cooperative game).

Game 1: Kelly proportional-allocation (bidding) game, Nash equilibrium.
Game 2: transferable-utility cooperative game over pooled spectrum
        (Shapley value, core, Nash bargaining solution).
Author: Nicholas Sydorenko
"""
import itertools
import os
import numpy as np
from scipy.optimize import brentq, minimize_scalar, linprog

N = 273                                   # RBs (100 MHz, 30 kHz SCS)
K = ["URLLC", "eMBB", "mMTC"]
W_PRIO = np.array([2.0, 1.0, 0.5])        # slice priority weights
BETA = np.array([0.10, 0.85, 0.05])       # static baseline shares
E = BETA * N                              # endowments
FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")


def sla_minimums(n_urllc_users=6):
    """m_k = users x RBs per user (per-user RB counts from the SLA arithmetic)."""
    n_u = int(np.ceil(8 * 32 / (360e3 * 1.0 * 0.2e-3)))       # 4 RBs
    n_e = int(np.ceil(40e6 / (360e3 * 5.0)))                  # 23 RBs
    n_m = int(np.ceil(0.2e6 / (360e3 * 0.6)))                 # 1 RB
    return np.array([n_urllc_users * n_u, 8 * n_e, 10 * n_m], float)


def util(x, m):
    return W_PRIO * m * np.log1p(np.asarray(x) / m)


def waterfill(m, cap, floor=None):
    """max sum U_k s.t. sum x = cap (optionally x >= floor): U_k'(x_k) = lam."""
    fl = np.zeros_like(m) if floor is None else floor
    f = lambda lam: np.maximum(fl, W_PRIO[:len(m)] * m / lam - m).sum() - cap
    lam = brentq(f, 1e-9, 1e3)
    return np.maximum(fl, W_PRIO * m / lam - m), lam


def kelly_ne(m):
    """NE of the bidding game: U_k'(x_k)(1 - x_k/N) = p with sum x = N."""
    def x_of_p(p):
        out = []
        for w, mk in zip(W_PRIO, m):
            g = lambda x: w * mk / (mk + x) * (1 - x / N) - p
            out.append(0.0 if g(0) <= 0 else brentq(g, 0, N))
        return np.array(out)
    p = brentq(lambda p: x_of_p(p).sum() - N, 1e-9, W_PRIO.max())
    x = x_of_p(p)
    return x, p, p * x                      # allocation, price, bids


def payoff(k, b, bids, m):
    bb = bids.copy(); bb[k] = b
    B = bb.sum()
    return W_PRIO[k] * m[k] * np.log1p(N * b / B / m[k]) - b


def best_response_dynamics(m, iters=15, b0=(1.0, 1.0, 1.0)):
    bids = np.array(b0, float)
    hist = [bids.copy()]
    for _ in range(iters):
        for k in range(3):
            r = minimize_scalar(lambda b: -payoff(k, b, bids, m), bounds=(1e-9, 1e4),
                                method="bounded", options={"xatol": 1e-10})
            bids[k] = r.x
        hist.append(bids.copy())
    return np.array(hist)


def coalition_values(m):
    v = {(): 0.0}
    for r in (1, 2, 3):
        for S in itertools.combinations(range(3), r):
            idx = list(S)
            if r == 1:
                v[S] = float(W_PRIO[S[0]] * m[S[0]] * np.log1p(E[S[0]] / m[S[0]]))
            else:
                w = W_PRIO[idx]
                f = lambda lam: np.maximum(0, w * m[idx] / lam - m[idx]).sum() - E[idx].sum()
                lam = brentq(f, 1e-9, 1e3)
                x = np.maximum(0, w * m[idx] / lam - m[idx])
                v[S] = float((w * m[idx] * np.log1p(x / m[idx])).sum())
    return v


def shapley_i(v, i):
    from math import factorial
    others = [j for j in range(3) if j != i]
    phi = 0.0
    for r in range(3):
        for S in itertools.combinations(others, r):
            S2 = tuple(sorted(S + (i,)))
            phi += factorial(r) * factorial(2 - r) / 6 * (v[S2] - v[S])
    return phi


def core_info(v, phi):
    sets = [S for S in v if 0 < len(S) < 3]
    in_core = all(phi[list(S)].sum() >= v[S] - 1e-9 for S in sets)
    # core non-empty? LP: any x with sum = v(N), x(S) >= v(S)
    A = [[-1.0 if i in S else 0.0 for i in range(3)] for S in sets]
    res = linprog(np.zeros(3), A_ub=A, b_ub=[-v[S] for S in sets],
                  A_eq=[[1, 1, 1]], b_eq=[v[(0, 1, 2)]], bounds=[(None, None)] * 3)
    key = lambda S: tuple(sorted(S))
    subs = [set(S) for S in v if S]
    superadd = all(v[key(S | T)] >= v[key(S)] + v[key(T)] - 1e-9
                   for S in subs for T in subs if not S & T)
    convex = all(v[key(S | T)] + (v[key(S & T)] if S & T else 0.0) >= v[key(S)] + v[key(T)] - 1e-9
                 for S in subs for T in subs)
    return in_core, res.status == 0, superadd, convex


def nbs(m):
    """Nash bargaining with side payments (TU).

    Without transfers the only feasible point with all gains >= 0 is x = e, because
    U_k is strictly increasing and sum x = sum e (gains > 0 for all k would need x_k > e_k
    for all k). With credits, the RB split is the utilitarian optimum and the NBS maximises
    prod(u_k - d_k) over sum u = v(N): equal surplus split u_k = d_k + (v(N) - sum d)/3.
    """
    x, _ = waterfill(m, N)
    d = W_PRIO * m * np.log1p(E / m)
    u = d + (util(x, m).sum() - d.sum()) / 3
    return x, u, u - util(x, m)          # RB split, bargained utilities, credit transfers


def solve(m_urllc_users):
    m = sla_minimums(m_urllc_users)
    r = {"m": m}
    r["static"] = E.copy()
    r["x_ne"], r["p"], r["bids"] = kelly_ne(m)
    r["hist"] = best_response_dynamics(m)
    r["x_opt"], r["lam"] = waterfill(m, N)
    r["x_ce"] = r["x_opt"]                      # competitive eq. = social optimum
    r["U_ne"], r["U_opt"], r["U_static"] = util(r["x_ne"], m), util(r["x_opt"], m), util(E, m)
    r["eff"] = r["U_ne"].sum() / r["U_opt"].sum()
    r["x_sla"], _ = waterfill(m, N, floor=m)
    r["v"] = coalition_values(m)
    r["phi"] = np.array([shapley_i(r["v"], i) for i in range(3)])
    r["core"] = core_info(r["v"], r["phi"])
    r["x_nbs"], r["U_nbs"], r["transfer"] = nbs(m)
    r["d"] = r["U_static"]
    return r


def plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"nominal": "Nominal (6 URLLC users)", "surge": "URLLC surge (12 URLLC users)"}
    cols = ["#4c72b0", "#dd8452", "#55a868"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, (s, r) in zip(ax, res.items()):
        for k in range(3):
            a.plot(r["hist"][:, k], color=cols[k], label=K[k])
            a.axhline(r["bids"][k], color=cols[k], ls=":", lw=0.8)
        a.set(title=names[s], xlabel="Gauss-Seidel sweep", ylabel="bid b_k"); a.legend()
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig1_bid_convergence.png", dpi=200)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lab = ["Static", "Kelly NE", "Social opt. (= NBS split)", "SLA-constrained opt."]
    for a, (s, r) in zip(ax, res.items()):
        xs = [r["static"], r["x_ne"], r["x_opt"], r["x_sla"]]
        for j, x in enumerate(xs):
            a.bar(np.arange(3) + (j - 1.5) * 0.2, x, 0.2, label=lab[j])
        for k in range(3):
            a.hlines(r["m"][k], k - 0.4, k + 0.4, colors="k", linestyles="--", lw=1.2,
                     label="SLA min" if k == 0 else None)
        a.set_xticks(range(3)); a.set_xticklabels(K); a.set(title=names[s], ylabel="RBs")
        a.set_ylim(0, 310); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig2_allocations.png", dpi=200)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, (s, r) in zip(ax, res.items()):
        alone = [r["v"][(k,)] for k in range(3)]
        a.bar(np.arange(3) - 0.2, alone, 0.4, label="Standalone v({k})")
        a.bar(np.arange(3) + 0.2, r["phi"], 0.4, label="Shapley value")
        a.set_xticks(range(3)); a.set_xticklabels(K); a.set(title=names[s], ylabel="utility"); a.set_ylim(0, 215); a.legend()
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig3_shapley.png", dpi=200)


def main():
    os.makedirs(FIGS, exist_ok=True)
    np.set_printoptions(precision=4, suppress=True)
    res = {"nominal": solve(6), "surge": solve(12)}
    for s, r in res.items():
        print(f"\n===== {s} =====  m = {r['m']}  sum m = {r['m'].sum()}")
        print("static", r["static"], "U", r["U_static"], "sum", r["U_static"].sum())
        print("NE x", r["x_ne"], "price p", r["p"], "bids", r["bids"])
        print("NE U", r["U_ne"], "sum", r["U_ne"].sum())
        print("BR dynamics final bids", r["hist"][-1])
        print("opt x", r["x_opt"], "lambda", r["lam"], "U", r["U_opt"], "sum", r["U_opt"].sum())
        print("efficiency", r["eff"])
        print("NE SLA violations:", [K[k] for k in range(3) if r["x_ne"][k] < r["m"][k] - 1e-9],
              "shortfall", np.maximum(0, r["m"] - r["x_ne"]))
        print("opt SLA violations:", [K[k] for k in range(3) if r["x_opt"][k] < r["m"][k] - 1e-9])
        print("static SLA violations:", [K[k] for k in range(3) if r["static"][k] < r["m"][k] - 1e-9])
        print("SLA-constrained opt x", r["x_sla"], "sum U", util(r["x_sla"], r["m"]).sum())
        for S, val in r["v"].items():
            print("v", tuple(K[i] for i in S), round(val, 4))
        print("Shapley", r["phi"], "sum", r["phi"].sum(), "v(N)", r["v"][(0, 1, 2)])
        print("Shapley in core, core nonempty, superadditive, convex:", r["core"])
        print("NBS x", r["x_nbs"], "utilities", r["U_nbs"], "gains", r["U_nbs"] - r["d"], "credit transfers", r["transfer"])
    plots(res)

    # self-checks
    for s, r in res.items():
        for key in ("x_ne", "x_opt", "x_nbs", "x_sla"):
            assert abs(r[key].sum() - N) < 1e-6, (s, key)
        for k in range(3):
            base = payoff(k, r["bids"][k], r["bids"], r["m"])
            for f in (0.99, 1.01):
                assert payoff(k, f * r["bids"][k], r["bids"], r["m"]) <= base + 1e-9, (s, k, f)
        assert abs(r["phi"].sum() - r["v"][(0, 1, 2)]) < 1e-9
        assert r["U_opt"].sum() >= r["U_ne"].sum() - 1e-9
        assert np.allclose(r["hist"][-1], r["bids"], atol=1e-3)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
