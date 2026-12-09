"""Scores the four_method_sweep, Part B grid (switch-loss ["aux"] + neurogenesis, k x rho,
9 configs/method, 5 orderings/config) from the run directories scripts/stageC_launch_ordinal.sh /
scripts/stageC_launch_rest.sh produce.

Metrics per run, from runs/<run_id>[_split{S}]/ :
  A          overall_acc_seen, the last task_end record (also mirrors make_results.py's
             log-grep convention: the same value is printed as "overall_seen=" in the run's
             runs/<run_id>.log).
  F          forgetting (Chaudhry et al. 2018): mean over tasks j < T-1 of
             (peak accuracy on j over all t >= j) - (final accuracy on j), from acc_matrix.npy.
  BWT        backward transfer (Lopez-Paz & Ranzato 2017): mean over j < T-1 of
             acc_matrix[T-1, j] - acc_matrix[j, j].
  plasticity mean over t of acc_matrix[t, t] (accuracy on task t right after learning it).
  dead_ever  dead_ever from the last task_end record.
  gini       Gini coefficient of final per-neuron usage (wins.npy, summed over tasks).

A_readk and the died/near-dead neuron split (vs. just dead_ever) are not computed here -- they'd
need a read-k rerun (see analysis/kanerva_readk.py's pattern) / wins.npy deltas across tasks
respectively; left as a follow-up, not required by this sweep's own predictions.

No SDMLP baseline comparison here: job A (SDMLP + maturation) is out of this scope, so each config
is reported on its own, not as a paired diff.

  .venv/bin/python analysis/four_method_sweep_results.py
"""
import json
import os
import statistics as st

import numpy as np

SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
SPLIT_NAMES = ["ordinal", "s3", "s15", "s27", "s97"]

K_VALUES = [1, 10, 25]
RHO_VALUES = [0, 0.01, 0.2]
METHOD_NAMES = {"aux": "Switch loss (aux)", "neurogen": "Neurogenesis"}


def rho_tag(rho):
    return ("0" if rho == 0 else f"{rho:g}").replace(".", "p")


def last_task_end(run_dir):
    p = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(p):
        return None
    recs = [json.loads(l) for l in open(p) if l.strip()]
    task_ends = [r for r in recs if r.get("type") == "task_end"]
    if not task_ends:
        return None
    return task_ends[-1]


def run_metrics(run_dir):
    rec = last_task_end(run_dir)
    acc_matrix_path = os.path.join(run_dir, "acc_matrix.npy")
    wins_path = os.path.join(run_dir, "wins.npy")
    if rec is None or not os.path.exists(acc_matrix_path):
        return None
    M = np.load(acc_matrix_path)  # [T, T], M[t, j] = acc on task j after training through task t
    T = M.shape[0]
    with np.errstate(invalid="ignore"):
        peak = np.nanmax(M, axis=0)  # peak accuracy on each task j over all t
        final = M[T - 1]
        F = float(np.nanmean((peak - final)[:T - 1])) if T > 1 else 0.0
        BWT = float(np.nanmean((final - np.diag(M))[:T - 1])) if T > 1 else 0.0
        plasticity = float(np.nanmean(np.diag(M)))
    gini = None
    if os.path.exists(wins_path):
        w = np.load(wins_path).sum(axis=0).astype(float)
        if w.sum() > 0:
            w_sorted = np.sort(w)
            n = len(w_sorted)
            cum = np.cumsum(w_sorted)
            gini = float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)
    return dict(A=rec["overall_acc_seen"], F=F, BWT=BWT, plasticity=plasticity,
                dead_ever=rec.get("dead_ever"), gini=gini)


def config_result(run_id):
    per_split = []
    for s in SPLITS:
        m = run_metrics(f"runs/{run_id}{s}")
        if m is None:
            return None
        per_split.append(m)
    return per_split


def fmt_mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return "n/a" if not vals else f"{vals[0]:.3f}"
    return f"{st.mean(vals):.3f} ± {st.stdev(vals):.3f}"


def main():
    out = ["# four_method_sweep, Part B results (switch-loss + neurogenesis, k x rho)", "",
           "Mean ± sd over 5 orderings (ordinal + split_seed 3/15/27/97), seed 0, --no_val protocol "
           "(not comparable to results.md's other rows -- see EXPERIMENTS.md).", "",
           "| Method | k | rho | A | F | BWT | plasticity | dead_ever | gini |",
           "|---|---|---|---|---|---|---|---|---|"]
    rows_found = 0
    for method_name in METHOD_NAMES:
        for k in K_VALUES:
            for rho in RHO_VALUES:
                run_id = f"fourmeth_{method_name}_k{k}_rho{rho_tag(rho)}"
                per_split = config_result(run_id)
                if per_split is None:
                    out.append(f"| {METHOD_NAMES[method_name]} | {k} | {rho} | pending | | | | | |")
                    continue
                rows_found += 1
                row = [fmt_mean_sd([m[key] for m in per_split]) for key in
                       ("A", "F", "BWT", "plasticity", "dead_ever", "gini")]
                out.append(f"| {METHOD_NAMES[method_name]} | {k} | {rho} | " + " | ".join(row) + " |")
    out.append("")
    out.append(f"({rows_found}/18 configs finished all 5 orderings.)")

    with open("analysis/four_method_sweep_results.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
