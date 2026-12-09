"""E7: k x rho sweep, no pre-training, 5 orderings each (mean +- sd over orderings).

k in {1, 10, 25} x rho in {0, 0.01, 0.2} x {SDMLP, aux, maturation, neurogenesis} = 36 configs x 5 orderings
= 180 runs. NGA not added yet: definition pending. Homeostatic/flyout: reference rows from E4 only.

rho = switch point in units of the images the GABA counters see in task 1. Protocol: E3/E4 settings (test sets,
2,000 epochs/task, seed 0) but with --no_val: no per-epoch validation pass, because upstream's pass runs the
test images through the training forward and increments the GABA counters (TopK_Act has no self.training
check), so test images would steer the switch and every counter-based method (aux, maturation). Accuracy is
the logger's read-only task-end evaluation, unchanged. Task 1 then shows the counters 10,000 training images
x 2,000 epochs = 20M images:  s = rho * 20e6. Not directly comparable with E3/E4 numbers (val pass on);
SDMLP is rerun inside this grid, so all comparisons are like for like.
  rho 0    -> s = 1      (no GABA switch: lambda = 1 after a neuron's first firing; s = 0 would divide by zero)
  rho 0.01 -> s = 200k   (paper: 250k)
  rho 0.2  -> s = 4M     (inside the valley; E3a's 5M was rho ~0.21)
Maturation's U is an absolute activation count; it is scaled with k (U = 1e6 * k/10, as in E6) so that the
threshold matures on the same schedule at every k. Neurogenesis: E4d defaults (n0 400, +50 every
700 epochs). Aux: lifetime share f, two-sided, alpha = 0.03 (tuned at k=10 only).
--no_step_log only drops per-step records; --eval_every 50 records read-only accuracy on every seen task every 50
epochs (replaces the validation curves). Logging is side-effect free.
A also runs the joint-training upper bound (run_iid.py, k = 1, 10, 25, s as rho 0.01, leak-free).

Writes scripts/ks_jobs_A.txt (SDMLP + maturation) and scripts/ks_jobs_B.txt (aux + neurogenesis); all 5 orderings of a
config on one machine. Run with: scripts/queue.sh 14 scripts/ks_jobs_A.txt
"""
KS = [1, 10, 25]
RHOS = {"0": 1, "0.01": 200_000, "0.2": 4_000_000}
SPLITS = [None, 3, 15, 27, 97]


def method_args(m, k):
    if m == "sdmlp":
        return "run_logged.py"
    if m == "aux":
        return "run_variant.py --variant aux --auxf life --aux_sided two --alpha 0.03"
    if m == "matur":
        return f"run_variant.py --variant maturation --U {int(1e6 * k / 10)}"
    if m == "neurogen":
        return "run_variant.py --variant neurogenesis --n0 400 --cohort 50 --every 700"


configs = [(m, k, r) for m in ["sdmlp", "matur", "aux", "neurogen"] for k in KS for r in RHOS]
A = [c for c in configs if c[0] in ("sdmlp", "matur")]
B = [c for c in configs if c[0] in ("aux", "neurogen")]


def lines(cfgs):
    out = []
    for m, k, r in cfgs:
        for sp in SPLITS:
            rid = f"e7_{m}_k{k}_rho{r}" + ("" if sp is None else f"_split{sp}")
            sa = "" if sp is None else f" --split_seed {sp}"
            out.append(f"{rid} {method_args(m, k)} --seed 0 --k {k} --gaba_T {RHOS[r]}{sa} --no_val --no_step_log --eval_every 50")
    return out


# Joint-training upper bound (all 10 classes at once, same step budget), same s as rho 0.01, leak-free.
IID = [f"e7_iid_k{k}_rho0.01 run_iid.py --seed 0 --k {k} --gaba_T {RHOS['0.01']} --no_val --eval_every 50" for k in KS]

if __name__ == "__main__":
    import argparse, re
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs=2, metavar=("NAME", "SCRIPT_ARGS"),
                    help='a new method on the same grid, e.g. --add mymeth "run_mymeth.py --gamma 0.1" -> scripts/ks_jobs_C.txt. '
                         'SCRIPT_ARGS = the runner and the method\'s own knobs only; seed, k, s, split, logging flags are added here.')
    ap.add_argument("--file", default="C")
    a = ap.parse_args()
    if a.add:
        name, margs = a.add
        assert re.fullmatch(r"[a-z][a-z0-9]*", name), "method name: lowercase letters/digits, no underscores"
        assert name not in ("sdmlp", "matur", "aux", "neurogen", "iid"), "name taken"
        for bad in ("--seed", "--k ", "--gaba_T", "--split_seed", "--no_val", "--eval_every", "--epochs_per_task",
                    "--lr", "--load_path", "--split_subdir", "--n_tasks", "--run_id", "--nneurons", "--opt"):
            assert bad not in margs + " ", f"{bad} is fixed by the protocol; do not pass it"
        method_args_orig = method_args
        method_args = lambda m, k: margs if m == name else method_args_orig(m, k)  # noqa: E731
        cfgs = [(name, k, r) for k in KS for r in RHOS]
        with open(f"scripts/ks_jobs_{a.file}.txt", "w") as f:
            f.write(f"# E7 k x rho sweep, method {name}: {len(cfgs)} configs x 5 orderings (make_ks_jobs.py --add)\n")
            f.write("\n".join(lines(cfgs)) + "\n#END\n")
        print(f"wrote scripts/ks_jobs_{a.file}.txt: {len(cfgs)} configs, {5 * len(cfgs)} runs")
        raise SystemExit
    for name, cfgs in [("A", A), ("B", B)]:
        extra = IID if name == "A" else []
        with open(f"scripts/ks_jobs_{name}.txt", "w") as f:
            f.write(f"# E7 k x rho sweep, machine {name}: {len(cfgs)} configs x 5 orderings (generated by make_ks_jobs.py)\n")
            f.write("\n".join(extra + lines(cfgs)) + "\n#END\n")
        print(name, len(cfgs), "configs,", 5 * len(cfgs), "runs")
