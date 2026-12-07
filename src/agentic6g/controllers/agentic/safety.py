"""Safety check on a candidate plan: budgets C4/C5 and predicted URLLC delay C1."""
import numpy as np

from ...plans import PLANS
from . import tools


def safe(plan, state, cfg, margin, m=None):
    """True if plan (index or dict) meets C4, C5 and the margin-tightened C1; m is an optional cached what-if."""
    p = PLANS[plan] if isinstance(plan, (int, np.integer)) else plan
    idx = plan if isinstance(plan, (int, np.integer)) else None
    if p["beta"].sum() > 1 + 1e-9 or p["p_frac"] > 1 + 1e-9:
        return False
    if p["beta"][0] < tools.min_resource(state, cfg)[0] * (1 + margin):
        return False
    if m is None and idx is None:
        return True
    m = m if m is not None else tools.what_if(state, idx, cfg)
    d = np.asarray(m["delay_ms"])[np.asarray(state["slice"]) == 0]
    return bool(d.size == 0 or d.mean() <= cfg["sla"]["urllc_delay_ms"] * (1 - margin))
