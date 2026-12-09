"""Runs every NGA/tests/test_*.py as its own subprocess (NGA.layer.install() patches global class
state and is guarded against being called twice, so each test needing its own config gets a fresh
Python process) and prints PASS/FAIL per test, matching this repo's plain-script test convention
(no pytest). Run from anywhere:

  .venv/bin/python NGA/tests/run_all.py
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TESTS = sorted(HERE.glob("test_*.py"))

n_fail = 0
for t in TESTS:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(t)], cwd=str(ROOT), env=env, capture_output=True, text=True)
    ok = r.returncode == 0
    print(f"{'PASS' if ok else 'FAIL'}: {t.name}")
    if not ok:
        n_fail += 1
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])

print(f"\n{len(TESTS) - n_fail}/{len(TESTS)} tests passed")
sys.exit(1 if n_fail else 0)
