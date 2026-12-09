"""Scores the nga4c_nobreadth_k_rho_queue grid (NGA-4-no_breadth, k x rho, 9 configs) from the
4 random-seed splits only (ordinal not included -- run separately, see EXPERIMENTS.md). Same
metrics/helpers as analysis/four_method_sweep_results.py; see that file's docstring for
definitions.

rho=0 configs (c0=1) fail NGA/config.py's validate() -- "commitment_c0=1.0 looks wrong for
commitment_kind='activation_count' ... plausible range [100, 1e+08]" -- for all 3 k values, so
those 3/9 configs never ran (0/4 splits each). Reported as "failed (validation)" here, not pending.

  .venv/bin/python analysis/nga4c_k_rho_results.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.four_method_sweep_results import config_result, fmt_mean_sd, rho_tag  # noqa: E402

SPLITS_ONLY = ["_split3", "_split15", "_split27", "_split97"]
K_VALUES = [1, 10, 25]
RHO_VALUES = [0, 0.01, 0.2]


def config_result_rest_only(run_id):
    per_split = []
    for s in SPLITS_ONLY:
        from analysis.four_method_sweep_results import run_metrics
        m = run_metrics(f"runs/{run_id}{s}")
        if m is None:
            return None
        per_split.append(m)
    return per_split


def main():
    out = ["# nga4c_nobreadth_k_rho_queue results (NGA-4-no_breadth, k x rho)", "",
           "Mean ± sd over 4 splits (seed 0, split_seed 3/15/27/97) -- ordinal not included "
           "yet, see EXPERIMENTS.md. --no_val protocol, same as four_method_sweep Part B.", "",
           "| k | rho | A | F | BWT | plasticity | dead_ever | gini |",
           "|---|---|---|---|---|---|---|---|"]
    rows_found = 0
    rows_failed = 0
    for k in K_VALUES:
        for rho in RHO_VALUES:
            run_id = f"nga4c_nobreadth_k{k}_rho{rho_tag(rho)}"
            per_split = config_result_rest_only(run_id)
            if per_split is None:
                if rho == 0:
                    out.append(f"| {k} | {rho} | failed† | n/a | n/a | n/a | n/a | n/a |")
                    rows_failed += 1
                else:
                    out.append(f"| {k} | {rho} | pending | n/a | n/a | n/a | n/a | n/a |")
                continue
            rows_found += 1
            row = [fmt_mean_sd([m[key] for m in per_split]) for key in
                   ("A", "F", "BWT", "plasticity", "dead_ever", "gini")]
            out.append(f"| {k} | {rho} | " + " | ".join(row) + " |")
    out.append("")
    out.append(f"({rows_found}/9 configs finished 4/4 splits; {rows_failed}/9 failed at startup "
               f"[validation error, never ran]; {9 - rows_found - rows_failed}/9 pending.)")
    if rows_failed:
        out.append("")
        out.append("†failed at startup — NGA/config.py's validate() rejects "
                    "commitment_c0=1 as out of its plausible range [100, 1e8] for "
                    "commitment_kind='activation_count'.")

    with open("analysis/nga4c_k_rho_results.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
