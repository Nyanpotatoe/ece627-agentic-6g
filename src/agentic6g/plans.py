"""90-plan action space (6 RB splits x 3 power levels x 5 CPU splits) and utility."""
import itertools

import numpy as np

BETAS = [[0.10, 0.85, 0.05], [0.15, 0.80, 0.05], [0.20, 0.75, 0.05],
         [0.10, 0.80, 0.10], [0.15, 0.75, 0.10], [0.25, 0.70, 0.05]]
P_FRACS = [0.5, 0.75, 1.0]
F_SPLITS = [[0.5, 0.3, 0.2], [0.6, 0.3, 0.1], [0.4, 0.4, 0.2], [0.7, 0.2, 0.1], [0.34, 0.33, 0.33]]

PLANS = [{"beta": np.array(b), "p_frac": p, "f_split": np.array(f)}
         for b, p, f in itertools.product(BETAS, P_FRACS, F_SPLITS)]
STATIC_IDX = next(i for i, p in enumerate(PLANS)
                  if p["beta"].tolist() == BETAS[0] and p["p_frac"] == 1.0 and p["f_split"].tolist() == F_SPLITS[0])


def utility(m, intent):
    """w_thr*thr_E_norm - w_energy*power/p_max - w_sla*(2*viol_U + viol_E + 0.5*viol_M)."""
    v = m["viol"]
    return (intent["w_thr"] * m["thr_E_norm"] - intent["w_energy"] * m["power_frac"]
            - intent["w_sla"] * (2 * v[0] + v[1] + 0.5 * v[2]))
