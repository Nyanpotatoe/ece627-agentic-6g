"""Append-only k-NN memory of (context, plan, utility, violation)."""
import numpy as np


class Memory:
    def __init__(self, k=20, cap=20000):
        self.k, self.cap = k, cap
        self.ctx = np.zeros((0, 0))
        self.plan = np.zeros(0, int)
        self.util = np.zeros(0)
        self.viol = np.zeros(0)

    def __len__(self):
        return len(self.plan)

    def add(self, context, plan_idx, utility, viol):
        """Store one realized outcome; drops the oldest entries beyond the cap."""
        c = np.asarray(context, float)[None]
        self.ctx = c if len(self) == 0 else np.vstack([self.ctx, c])[-self.cap:]
        self.plan = np.append(self.plan, int(plan_idx))[-self.cap:]
        self.util = np.append(self.util, float(utility))[-self.cap:]
        self.viol = np.append(self.viol, float(viol))[-self.cap:]

    def query(self, context):
        """Return [(plan_idx, mean_utility, mean_viol)] over the k nearest contexts (standardized)."""
        if len(self) == 0:
            return []
        sd = self.ctx.std(0)
        sd[sd < 1e-9] = 1.0
        d = (((self.ctx - self.ctx.mean(0)) / sd - (np.asarray(context, float) - self.ctx.mean(0)) / sd) ** 2).sum(1)
        nn = np.argsort(d, kind="stable")[: self.k]
        return [(int(p), float(self.util[nn][self.plan[nn] == p].mean()), float(self.viol[nn][self.plan[nn] == p].mean()))
                for p in np.unique(self.plan[nn])]

    def n_neighbors(self):
        """Number of entries a query would use."""
        return min(self.k, len(self))

    def save(self, path):
        """Write the memory to an .npz file."""
        np.savez(path, ctx=self.ctx, plan=self.plan, util=self.util, viol=self.viol)

    def load(self, path):
        """Read a memory written by save."""
        z = np.load(path)
        self.ctx, self.plan, self.util, self.viol = z["ctx"], z["plan"], z["util"], z["viol"]
        return self
