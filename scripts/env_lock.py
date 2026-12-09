"""Environment / code / data lock for the E7 final-results sweep (shared between machines).

  .venv/bin/python scripts/env_lock.py            # check against scripts/env_lock.json; exit 1 on any hard mismatch
  .venv/bin/python scripts/env_lock.py --quiet    # same, prints only failures (used by scripts/run_one.sh)
  .venv/bin/python scripts/env_lock.py --write --i-am-the-reference-machine   # owner only: (re)write the lock

Hard failures (the run must not start):
  - Python is not 3.9
  - any CORE package version differs (torch, torchvision, pytorch-lightning, torchmetrics, numpy, scipy)
  - any PROTECTED code file differs (upstream code + the shared runner/logger/method code + job runner):
    a new method goes in a NEW file, never into these
  - any DATA file differs (CIFAR-10 embeddings, the 5 orderings' splits, the tuning splits)
Warnings only: other packages, Python patch version, CPU architecture / OS. Whether a different
architecture changes numerics is settled by scripts/golden_check.py, not here.
"""
import argparse
import glob
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = os.path.join(ROOT, "scripts", "env_lock.json")
CORE = ["torch", "torchvision", "pytorch-lightning", "torchmetrics", "numpy", "scipy"]
PROTECTED_GLOBS = ["models/*.py", "py_scripts/*.py", "sdm_logging/*.py", "run_logged.py", "run_variant.py",
                   "run_iid.py", "scripts/queue.sh", "scripts/run_one.sh", "scripts/env_lock.py",
                   "scripts/golden_check.py", "analysis/e7_results.py", "scripts/make_ks_jobs.py",
                   "scripts/ks_jobs_A.txt", "scripts/ks_jobs_B.txt", "scripts/golden_reference.json"]
DATA_GLOBS = ["data/ConvMixerEmbeddings/CIFAR10/*.pt"] + [
    f"data/splits/ConvMixerEmbeddings/{d}/*.pt"
    for d in ["CIFAR10", "CIFAR10_RandSeed_3", "CIFAR10_RandSeed_15", "CIFAR10_RandSeed_27", "CIFAR10_RandSeed_97",
              "CIFAR10_tune", "CIFAR10_RandSeed_15_tune"]]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files(globs):
    out = []
    for g in globs:
        out += sorted(glob.glob(os.path.join(ROOT, g)))
    return [os.path.relpath(p, ROOT) for p in out]


def snapshot():
    pk = {d.metadata["Name"].lower(): d.version for d in md.distributions()}
    return dict(
        python=platform.python_version(), machine=platform.machine(), system=platform.system(),
        mac_ver=platform.mac_ver()[0], packages=dict(sorted(pk.items())),
        code={p: sha(os.path.join(ROOT, p)) for p in files(PROTECTED_GLOBS)},
        data={p: sha(os.path.join(ROOT, p)) for p in files(DATA_GLOBS)},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--i-am-the-reference-machine", dest="owner", action="store_true",
                    help="required with --write: the lock is written once, on the reference machine, never elsewhere")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cur = snapshot()
    if a.write:
        if not a.owner:
            sys.exit("refusing: --write needs --i-am-the-reference-machine. On any other machine, fix the environment "
                     "to match the lock instead; rewriting it defeats the check.")
        json.dump(cur, open(LOCK, "w"), indent=1)
        with open(os.path.join(ROOT, "requirements.lock.txt"), "w") as f:
            f.write("".join(f"{n}=={v}\n" for n, v in cur["packages"].items()))
        print(f"wrote {LOCK} ({len(cur['code'])} code files, {len(cur['data'])} data files) and requirements.lock.txt")
        return
    ref = json.load(open(LOCK))
    lock_sha = sha(LOCK)[:16]
    hard, warn = [], []
    if cur["python"].rsplit(".", 1)[0] != ref["python"].rsplit(".", 1)[0]:
        hard.append(f"python {cur['python']} != {ref['python']}")
    elif cur["python"] != ref["python"]:
        warn.append(f"python patch {cur['python']} != {ref['python']}")
    for p in CORE:
        if cur["packages"].get(p) != ref["packages"].get(p):
            hard.append(f"package {p} {cur['packages'].get(p)} != {ref['packages'].get(p)}")
    for p, v in ref["packages"].items():
        if p not in CORE and cur["packages"].get(p) != v:
            warn.append(f"package {p} {cur['packages'].get(p)} != {v}")
    for kind in ["code", "data"]:
        for p, h in ref[kind].items():
            if p not in cur[kind]:
                hard.append(f"{kind} file missing: {p}")
            elif cur[kind][p] != h:
                hard.append(f"{kind} file differs: {p}")
        for p in cur[kind]:
            if p not in ref[kind]:
                hard.append(f"{kind} file not in lock: {p}")
    for key in ["machine", "system"]:
        if cur[key] != ref[key]:
            warn.append(f"{key} {cur[key]} != {ref[key]} (run scripts/golden_check.py)")
    if warn and not a.quiet:
        print("WARN:\n  " + "\n  ".join(warn))
    if hard:
        print("ENV LOCK FAILED, not running:\n  " + "\n  ".join(hard), file=sys.stderr)
        sys.exit(1)
    # always printed (also with --quiet, into runs/<id>.envcheck): lets the owner verify which lock a run was checked against
    print(f"env lock OK, lock sha256 {lock_sha} ({len(ref['code'])} code files, {len(ref['data'])} data files, "
          f"core packages match, {cur['machine']} {cur['system']} {cur['mac_ver']}, python {cur['python']})")


if __name__ == "__main__":
    main()
