"""Smoke check for major changes: pytest, then a quick h1 experiment."""
import subprocess
import sys

STAGES = [
    ("tests", [sys.executable, "-m", "pytest", "-q", "-x", "tests"]),
    ("h1 quick", [sys.executable, "experiments/run.py", "--suite", "h1",
                  "--quick", "--out", "results/smoke"]),
]

failed = False
for name, cmd in STAGES:
    ok = subprocess.run(cmd).returncode == 0
    failed |= not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
sys.exit(1 if failed else 0)
