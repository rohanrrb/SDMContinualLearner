"""Summarize a run directory and check it against LOGGING_SPEC 'Done when'.

  .venv/bin/python -m sdm_logging.summarize runs/<run_id>
"""
import json
import os
import sys

import numpy as np

rd = sys.argv[1]
cfg = json.load(open(os.path.join(rd, "config.json")))
T = len(cfg["task_split"])
required = ["config.json", "metrics.jsonl", "probe_indices.json", "acc_matrix.npy", "wins.npy", "weight_drift.csv"] + \
    [f"probe_topk_task{t}.npy" for t in range(T)] + [f"class_overlap_task{t}.npy" for t in range(T)] + \
    [f"checkpoints/task_{t}.pt" for t in range(T)]
missing = [f for f in required if not os.path.exists(os.path.join(rd, f))]
if not any(os.path.exists(os.path.join(rd, "checkpoints", n)) for n in ("pretrain.pt", "gaba_switch.pt")):
    missing.append("checkpoints/pretrain.pt (or gaba_switch.pt)")
print("missing files:", missing or "none")

recs = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]
by = {}
for r in recs:
    by.setdefault(r["type"], []).append(r)
print("record counts:", {k: len(v) for k, v in by.items()})

A = np.load(os.path.join(rd, "acc_matrix.npy"))
np.set_printoptions(precision=3, suppress=True)
print("acc_matrix R[t, j]:\n", A)
te = by.get("task_end", [])
print("\nper task end:")
for r in te:
    print(f" t={r['task']} overall_seen={r['overall_acc_seen']:.4f} acc_all_outputs={r['acc_all_outputs']:.4f} "
          f"recent_bias={r['recent_bias']:.3f} frac_ever_used={r['frac_ever_used']:.3f} "
          f"usage_eff_num={r['usage_eff_num']:.1f} recruited={r['recruited_t']} dead_ever={r['dead_ever']} "
          f"drift_old={r['drift_mean_old']} drift_fresh={r['drift_mean_fresh']} top1%share={r['drift_top1pct_share']:.3f} "
          f"overlap_within={r['overlap_within_task']} between={r['overlap_between_task']} assembly_drift={r['assembly_drift']}")
print("\nlearning speed:")
for r in by.get("learning_speed", []):
    print(f" task {r['task']} after {r['epoch_in_task']:>3} epochs: {r['test_acc_current_task']:.4f}")
for r in by.get("milestone", []):
    print("\nmilestone:", r)
ep = by.get("epoch", [])
if ep:
    sc = [r for r in ep if "spotcheck_dead_max_abs_change" in r]
    print(f"\nspot-checks of zero-win neurons: {len(sc)} epochs, max |dW| = {max([r['spotcheck_dead_max_abs_change'] for r in sc], default=None)}")
    for e in (0, 49, 99, 199, 499, 1999, len(ep) - 1):
        if e < len(ep):
            r = ep[e]
            print(f" epoch {r['epoch']}: n_active_mean={r['n_active_mean']:.2f} max={r['n_active_max']} "
                  f"frac_gaba_switched={r['frac_gaba_switched']:.3f} dead_current_task={r['dead_current_task']} "
                  f"train_acc={r['train_acc_current_task']:.3f}")
hashes = {r.get("probe_hash") for r in te}
print("\nprobe hash identical at every task end:", len(hashes) == 1)
end = by.get("run_end", [{}])[-1]
print("run_end:", end)
