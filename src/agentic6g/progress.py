"""Progress lines (done/total, pct, elapsed, rate, ETA over the last ~20 ticks) mirrored to results/progress.txt."""
import time
from collections import deque
from pathlib import Path

PATH = Path("results/progress.txt")
_LINES = {}


class Tracker:
    def __init__(self, key, total, unit="jobs"):
        self.key, self.total, self.unit, self.done = key, max(total, 1), unit, 0
        self.t0 = time.time()
        self.hist = deque([(self.t0, 0)], maxlen=21)
        self.show()

    def tick(self, n=1, done=None):
        """Advance by n (or set done) and refresh the line."""
        self.done = done if done is not None else self.done + n
        self.hist.append((time.time(), self.done))
        self.show()

    def show(self):
        t, d = self.hist[-1]
        t1, d1 = self.hist[0]
        rate = (d - d1) / (t - t1) if t > t1 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        _LINES[self.key] = (f"{self.key} {self.done}/{self.total} {100 * self.done / self.total:.0f}% "
                            f"elapsed {t - self.t0:.0f}s rate {rate:.2f} {self.unit}/s ETA {eta:.0f}s")
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_text("\n".join(_LINES.values()) + "\n")

    def finish(self):
        """Drop this line from the display."""
        _LINES.pop(self.key, None)
