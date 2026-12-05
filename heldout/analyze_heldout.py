"""E2 analysis: does learning vehicle classes cost other classes more when pre-training never saw vehicles?
  python3 heldout/analyze_heldout.py [--out analysis/heldout_summary.json]
Reads runs/short200_pre{ep50,ep50_noveh,ep50_randctrl}_s0[_splitS]/metrics.jsonl (task_end records:
per_class_acc after each task, keyed by CIFAR-10 class id) and learning_speed records.

Interference: for each task t >= 2 and each class c learned before t,
  drop = acc_c(after task t-1) - acc_c(after task t).
Grouped by whether task t contains a vehicle class (airplane, automobile, ship, truck)."""
import json, os, statistics as st, sys
VEH = {0, 1, 8, 9}
ARMS = {"baseline": "short200_preep50_s0", "no vehicles": "short200_preep50_noveh_s0", "control": "short200_preep50_randctrl_s0"}
SPLITS = ["", "_split3", "_split15", "_split27", "_split97"]
def load(rd):
    p = f"runs/{rd}/metrics.jsonl"
    if not os.path.exists(p): return None
    te, ls = [], []
    with open(p) as f:
        for l in f:
            if '"type": "task_end"' in l: te.append(json.loads(l))
            elif '"type": "learning_speed"' in l: ls.append(json.loads(l))
    if len(te) < 5: return None
    split = json.load(open(f"runs/{rd}/config.json"))["task_split"]
    P = [{int(k): v for k, v in r["per_class_acc"].items()} for r in sorted(te, key=lambda r: r["task"])]
    return split, P, ls, te[-1]["overall_acc_seen"]
def m(xs): return round(st.mean(xs), 3) if xs else None
def sd(xs): return round(st.stdev(xs), 3) if len(xs) > 1 else None
out = {}
for arm, base in ARMS.items():
    rows = [r for r in (load(base + s) for s in SPLITS) if r]
    if not rows: continue
    fin, fin_veh, fin_oth, own_veh, own_oth = [], [], [], [], []
    d_vt_all, d_nt_all, d_vt_veh, d_vt_oth, d_nt_veh, d_nt_oth = [], [], [], [], [], []
    speed = {1: {"veh": [], "oth": []}, 10: {"veh": [], "oth": []}}
    for split, P, ls, final in rows:
        fin.append(final)
        fin_veh += [P[4][c] for c in VEH]; fin_oth += [P[4][c] for c in range(10) if c not in VEH]
        for t, pair in enumerate(split):
            for c in pair: (own_veh if c in VEH else own_oth).append(P[t][c])
        for t in range(1, 5):
            vt = bool(VEH & set(split[t]))
            for tp in range(t):
                for c in split[tp]:
                    d = P[t - 1][c] - P[t][c]
                    (d_vt_all if vt else d_nt_all).append(d)
                    if vt: (d_vt_veh if c in VEH else d_vt_oth).append(d)
                    else: (d_nt_veh if c in VEH else d_nt_oth).append(d)
        for r in ls:
            key = "veh" if VEH & set(split[r["task"]]) else "oth"
            if r["epoch_in_task"] in speed: speed[r["epoch_in_task"]][key].append(r["test_acc_current_task"])
    out[arm] = dict(
        n_splits=len(rows),
        final_acc=m(fin), final_acc_std=sd(fin),
        final_acc_vehicle_classes=m(fin_veh), final_acc_other_classes=m(fin_oth),
        acc_when_learned_vehicle_classes=m(own_veh), acc_when_learned_other_classes=m(own_oth),
        drop_of_old_classes_during_vehicle_tasks=m(d_vt_all), n_vt=len(d_vt_all),
        drop_of_old_classes_during_other_tasks=m(d_nt_all), n_nt=len(d_nt_all),
        drop_during_vehicle_tasks_old_vehicle=m(d_vt_veh), drop_during_vehicle_tasks_old_other=m(d_vt_oth),
        drop_during_other_tasks_old_vehicle=m(d_nt_veh), drop_during_other_tasks_old_other=m(d_nt_oth),
        task_acc_epoch1_vehicle_tasks=m(speed[1]["veh"]), task_acc_epoch1_other_tasks=m(speed[1]["oth"]),
        task_acc_epoch10_vehicle_tasks=m(speed[10]["veh"]), task_acc_epoch10_other_tasks=m(speed[10]["oth"]),
    )
dst = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if dst: json.dump(out, open(dst, "w"), indent=1)
keys = list(next(iter(out.values())).keys())
print(f"{'':44}" + "".join(f"{a:>14}" for a in out))
for k in keys: print(f"{k:44}" + "".join(f"{str(out[a][k]):>14}" for a in out))
