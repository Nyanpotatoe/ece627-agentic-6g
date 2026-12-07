"""Fast-loop price-based RB split (HW3)."""
import numpy as np


def split_rbs(a, n_min, budget):
    """Split `budget` RBs: n = max(n_min, sqrt(a/lam)), bisection on lam so sum(n) = budget."""
    a = np.maximum(np.asarray(a, float), 1e-12)
    n_min = np.asarray(n_min, float)
    if n_min.sum() >= budget:  # infeasible: scale minimums down proportionally
        return n_min * (budget / n_min.sum()) if n_min.sum() > 0 else np.full(len(a), budget / len(a))
    lo, hi = 1e-18, 1e18  # sum(n) decreases in lam; keep hi feasible (sum <= budget)
    for _ in range(200):
        lam = np.sqrt(lo * hi)
        if np.maximum(n_min, np.sqrt(a / lam)).sum() > budget:
            lo = lam
        else:
            hi = lam
    n = np.maximum(n_min, np.sqrt(a / hi))
    return n * (budget / n.sum())  # factor >= 1 (tiny): keeps n >= n_min
