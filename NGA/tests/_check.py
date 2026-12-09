"""Dependency-free assertion helper, split out of _harness.py so tests that don't need a real
model (and so don't need py_scripts/models, which pull in pytorch_lightning) can avoid that
dependency entirely.
"""


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)
